# Wave 32 Partner (`D#51 x D#52`) Report: Closing the Prose BPB Penalty in Zero-Cross-Stage-Gradient `early_stage_kv` `K = 4` Pipelines (`n = 8`, `df = 7`)

Request `R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING`. Follow-up to `4fc2db84` (Wave 31). Freeze commit `fdbeb56d46bb714de399163d8845db4de0636e36` (pre-registration `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` committed in the same freeze commit, before any held-out seed ran). Single `O_EXCL` held-out run on `HELDOUT_SEEDS = (33401, 33412, 33423, 33434, 33445, 33456, 33467, 33478)` (`cohort_sha = 62a0d7853533e143`), `--workers 3`, `nice -n 10`, wall `434.4 s`, Host R WSL1 `Ubuntu` (CPU MLX, single host).

## Headline (read this first)

1. **Prose BPB penalty: substantially reduced, not closed.** Pairing `[salience_kv, tmt0]` in Stage 0 plus an RMSNorm-scaled detached Stage-0 rear residual cut prose BPB versus the Wave 31 reference `local_ce_k4_1124_tau1` (`1.150`) to `0.838` (`pair_lnh0_k4_2114_tau1`, `-0.3118`, `95%` CI `[-0.5420, -0.0817]`, `0/8` seeds worse, `p_holm = 0.04834` per-metric) and `0.836` (`pair_lnh0_k4_2123_tau1`, `-0.3134`, `p_holm = 0.04834`). The pairing alone (`pair_k4_2114_tau1`, `0.881`, `-0.2683`) is **not** significant after per-metric Holm (`p_holm = 0.06084`, `1/7/0`). Adding the residual on top of pairing is a further `-0.0436` (`p_holm = 0.01594`, `0/8/0`).
2. **A significant gap to E2E remains.** Versus `early_stage_kv::e2e_k1` (`0.689`), the best decoupled arms are still `+0.149` (`pair_lnh0_2114`) and `+0.148` (`pair_lnh0_2123`) BPB (`p_holm = 0.03586` each), against `+0.461` for the W31 reference. That is roughly a `68%` reduction of the penalty, not elimination. The two RMSNorm-residual arms differ from the decoupled `tmt0x7+swa` baseline by small point differences (`+0.006` and `+0.004` BPB); their `95%` CIs span roughly `±0.17` BPB in either direction, and no BPB equivalence margin was preregistered, so these data neither show a difference nor establish equivalence.
3. **Beyond-window recall: no loss detected, but no demonstrated gain either.** Pairing arms are `+12.9` to `+14.1 pp` above the W31 reference in this cohort, with every `95%` CI spanning zero (`[-3.78, +32.03]` best) and `p_holm >= 0.52`. By the pre-declared convention (lower CI bound `> -15 pp`) the data are consistent with recall *retention*; they do not show improvement, and they are underpowered for effects of this size (per-arm SD `22-30 pp`, bimodal across seeds).
4. **The W31 reference recall did not replicate on fresh seeds.** `local_ce_k4_1124_tau1` reached `43.62 +- 22.34%` beyond-window here versus `82.50 +- 23.86%` in Wave 31 (different cohort, `33201..33245`). Seed-level binding is bimodal (per-seed values below range from `25.5%` to `100%`), so absolute recall levels are cohort-dependent. All recall conclusions in this report are therefore about *relative* contrasts within this cohort, and the Wave 31 `+54 pp` headline should be read with this cohort's lower number in mind.
5. **All hard invariants held:** exact `0.0` cross-stage backward gradient on `100%` of decoupled steps (`0 / 1600` leak steps per decoupled cell, `8` seeds x `200` steps, checked every step), `1.10%` backbone parameter spread, `0B` freeze diff, `0B` diff on all Wave 26-31 files.

## Metric Scope & Disclosures

- **Multiplicity.** The confirmatory columns are **per-metric Holm** (`m = 5 / 4 / 5` contrasts per metric for Families A / B / C), as pre-registered. The `p_holm (pooled)` column adjusts across all `5 x m` tests in a family and is the conservative sensitivity analysis. **Every BPB claim above holds under per-metric Holm only**: under pooled Holm the Family A BPB contrasts are `0.345` / `0.290` (lnh0 arms) and `0.0797` (lnh0 vs pairing alone), none below `0.05`; only the Family B W31-vs-E2E BPB gap (`p_pooled = 0.01027`) survives pooling. Treat the BPB reductions as suggestive-to-moderate evidence, not a pooled-corrected confirmation. `recall_span16/48/80` rows are descriptive.
- **No `holm_ci`.** CIs are plain `95%` paired `t` intervals (`t_{0.975,7} = 2.365`), not simultaneous.
- **Parameter parity.** Backbone spread `1.10%` (`28,305` vs `28,616`; hard gate `<= 2.00%`). Training-only `LocalCEHead` modules (`25,635` params at `dim = 32`, `24,081` at `dim = 30`) are discarded at inference and **not** inside the gate; the total training-parameter spread across all cells is `90.57%` (decoupled cells train roughly `1.9x` the backbone's parameters). Decoupled-vs-E2E contrasts therefore compare a decoupled run with extra training-only capacity against an E2E run without it.
- **Trainer lag (`trainer_lag_impl = 'lagged_weight_recomputation'`):** the CPU trainer recomputes the upstream forward with `theta_{t-1}`; `Train tok/s` of decoupled cells (`~2.1-2.3k`) vs E2E (`~3.8k`) includes that extra forward **and** the per-step cross-stage gradient verification added in Wave 32. It is not a multi-device throughput measurement.
- **Analytic DAG schedule (`sim_schedule_kind = 'analytic_discrete_event_dag'`):** `Sim Bubble` and `Sim Speedup` are deterministic analytic models with `tau = 1` cached boundary buffers, not multi-GPU measurements.
- **Analytic stage memory (`stage_mem_kind = 'analytic_full_inventory'`):** `(B, T, D)` fp32 ceilings, vocab logits excluded. `[2,1,1,4]` + RMSNorm residual retains the detached Stage-0 output to the rear stage (`353.1 KB`); `[2,1,2,3]` + residual and `[2,1,1,4]` without residual stay at the W31 ceiling (`302.7 KB`, vs `454.0 KB` E2E). Measured `Peak RSS` is process memory reported separately (per spawn worker).
- **Single host, `n = 8`.** One CPU MLX host; per-arm recall SD is `22-30 pp`, so only effects of roughly `>= 25 pp` are detectable at `df = 7`. No GPU or cross-host replication is claimed.
- **Table generation.** The tables below were produced with the script's `report` subcommand from the published held-out JSON (SHA-256 below); the run's stdout capture contained only per-cell progress lines.

## Held-Out Tables

Seeds: `[33401, 33412, 33423, 33434, 33445, 33456, 33467, 33478]` (`n = 8`, `df = 7`, `cohort_sha = 62a0d7853533e143`), wall `434.4s`, workers `3`.

### Parameter Parity

| Backbone | Block stack | dim | Params | Delta vs min | KV Bank State |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa | 32 | 28,305 | +0.00% | 0.00 KB |
| `early_stage_kv` | salience_kv + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + tmt0 + swa | 30 | 28,616 | +1.10% | 2.19 KB |

Backbone parameter spread: **1.10%** (`<= 2.00%`).

Training-only `LocalCEHead` parameters (discarded at inference; not part of the backbone gate):

| Cell | Backbone params | `LocalCEHead` params | Total training params | Leak steps / checked steps |
| --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa::e2e_k1` | 28,305 | 0 | 28,305 | 0 / 0 |
| `tmt0x7+swa::local_ce_k4_1124_tau1` | 28,305 | 25,635 | 53,940 | 0 / 1600 |
| `early_stage_kv::e2e_k1` | 28,616 | 0 | 28,616 | 0 / 0 |
| `early_stage_kv::local_ce_k4_1124_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::pair_k4_2114_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::pair_lnh0_k4_2114_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |
| `early_stage_kv::pair_lnh0_k4_2123_tau1` | 28,616 | 24,081 | 52,697 | 0 / 1600 |

Total training-parameter spread across all cells (backbone + heads): **90.57%** (disclosed, not gated).

### Aggregate Performance, Analytic Stage Memory & Discrete-Event DAG Metrics

| Backbone | Regime | Partition | Cross-Stage Grad | Recall @16 | Recall @48 | Recall @80 | Beyond (@48/80) | Prose BPB | Bank Hit @48/80 | Peak Stage Mem | Sim Bubble (c=0/4) | Sim Speedup (c=0/4) | Peak RSS | Train tok/s |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | E2E | 29.95 ± 3.89% | 29.43 ± 5.30% | 26.04 ± 4.13% | 27.73 ± 4.19% | 0.710 ± 0.083 | n/a | 484.3 KB | 0.0% / 0.0% | 1.00x / 1.00x | 167.7 MB | 3,758 ± 249 |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 0.0 | 28.12 ± 3.94% | 29.30 ± 4.47% | 27.86 ± 2.77% | 28.58 ± 1.73% | 0.832 ± 0.088 | n/a | 322.9 KB | 0.0% / 0.0% | 1.00x / 1.01x | 165.2 MB | 2,206 ± 126 |
| `early_stage_kv` | `e2e_k1` | `[8]` | E2E | 51.95 ± 29.15% | 50.91 ± 29.89% | 47.40 ± 28.18% | 49.15 ± 28.81% | 0.689 ± 0.132 | 66.4% / 47.1% | 454.0 KB | 0.0% / 0.0% | 1.00x / 1.00x | 165.8 MB | 3,872 ± 201 |
| `early_stage_kv` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | 0.0 | 43.10 ± 23.90% | 44.27 ± 22.53% | 42.97 ± 22.33% | 43.62 ± 22.34% | 1.150 ± 0.273 | 75.9% / 62.4% | 302.7 KB | 0.0% / 0.0% | 1.00x / 1.01x | 173.2 MB | 2,287 ± 33 |
| `early_stage_kv` | `pair_k4_2114_tau1` | `[2,1,1,4]` | 0.0 | 59.90 ± 26.63% | 58.46 ± 27.00% | 57.03 ± 30.30% | 57.75 ± 28.46% | 0.881 ± 0.155 | 85.8% / 71.6% | 302.7 KB | 0.0% / 0.0% | 1.00x / 1.01x | 169.7 MB | 2,268 ± 38 |
| `early_stage_kv` | `pair_lnh0_k4_2114_tau1` | `[2,1,1,4]` | 0.0 | 57.55 ± 28.23% | 57.42 ± 29.13% | 55.60 ± 30.16% | 56.51 ± 29.56% | 0.838 ± 0.163 | 85.8% / 71.6% | 353.1 KB | 0.0% / 0.0% | 1.00x / 1.01x | 167.1 MB | 2,263 ± 45 |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | 0.0 | 55.86 ± 28.68% | 57.68 ± 28.58% | 55.86 ± 30.74% | 56.77 ± 29.55% | 0.836 ± 0.156 | 85.8% / 71.6% | 302.7 KB | 0.0% / 0.0% | 1.00x / 1.01x | 175.7 MB | 2,142 ± 31 |

### Per-Seed Breakdown (`early_stage_kv`: Beyond-Window Recall / Prose BPB)

| Seed | `e2e_k1` | `local_ce_k4_1124_tau1` | `pair_k4_2114_tau1` | `pair_lnh0_k4_2114_tau1` | `pair_lnh0_k4_2123_tau1` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `33401` | 95.3% / 0.669 | 25.5% / 1.005 | 55.7% / 0.892 | 48.4% / 0.816 | 49.5% / 0.783 |
| `33412` | 93.2% / 0.555 | 63.0% / 1.090 | 53.6% / 1.039 | 52.6% / 0.971 | 56.8% / 1.001 |
| `33423` | 50.0% / 0.841 | 27.1% / 1.008 | 34.4% / 1.010 | 33.3% / 0.962 | 30.2% / 0.949 |
| `33434` | 33.3% / 0.552 | 30.2% / 0.791 | 29.2% / 0.713 | 25.5% / 0.653 | 28.1% / 0.680 |
| `33445` | 33.3% / 0.900 | 29.2% / 1.571 | 66.7% / 1.082 | 69.3% / 1.073 | 67.7% / 1.060 |
| `33456` | 25.0% / 0.725 | 35.4% / 1.535 | 26.6% / 0.701 | 26.6% / 0.638 | 25.5% / 0.690 |
| `33467` | 35.4% / 0.703 | 88.5% / 1.193 | 99.5% / 0.895 | 100.0% / 0.893 | 100.0% / 0.865 |
| `33478` | 27.6% / 0.565 | 50.0% / 1.003 | 96.4% / 0.720 | 96.4% / 0.695 | 96.4% / 0.661 |

### Family A — Prose BPB Stabilization & Recall Tradeoff vs W31 `local_ce_k4_1124_tau1` (`m = 5` per metric)

`W/L/T` = number of seeds whose paired delta (first minus second arm of the contrast) is `> 0` / `< 0` / `= 0`. It is a sign count of the delta, not a quality verdict: for recall metrics `+` is better; for `prose_bpb` negative is better, so `0/8/0` means the delta was negative (BPB improved) on all `8` seeds.

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `pair_2114 - w31_1124` | +16.80 pp | [-2.54, +36.13] | +2.05 | 0.07905 | 0.31619 | 1.00000 | 7/1/0 | no |
| `recall_span16` | `pair_lnh0_2114 - w31_1124` | +14.45 pp | [-5.10, +34.01] | +1.75 | 0.12398 | 0.37193 | 1.00000 | 6/2/0 | no |
| `recall_span16` | `pair_lnh0_2123 - w31_1124` | +12.76 pp | [-6.74, +32.26] | +1.55 | 0.16569 | 0.37193 | 1.00000 | 5/3/0 | no |
| `recall_span16` | `pair_lnh0_2114 - pair_2114` | -2.34 pp | [-5.94, +1.25] | -1.54 | 0.16740 | 0.37193 | 1.00000 | 2/4/2 | no |
| `recall_span16` | `pair_lnh0_2123 - pair_lnh0_2114` | -1.69 pp | [-3.43, +0.05] | -2.30 | 0.05473 | 0.27364 | 1.00000 | 1/7/0 | no |
| `recall_span48` | `pair_2114 - w31_1124` | +14.19 pp | [-2.65, +31.03] | +1.99 | 0.08654 | 0.43269 | 1.00000 | 5/3/0 | no |
| `recall_span48` | `pair_lnh0_2114 - w31_1124` | +13.15 pp | [-5.92, +32.22] | +1.63 | 0.14704 | 0.44112 | 1.00000 | 5/3/0 | no |
| `recall_span48` | `pair_lnh0_2123 - w31_1124` | +13.41 pp | [-3.85, +30.68] | +1.84 | 0.10882 | 0.43530 | 1.00000 | 5/3/0 | no |
| `recall_span48` | `pair_lnh0_2114 - pair_2114` | -1.04 pp | [-4.68, +2.59] | -0.68 | 0.51984 | 1.00000 | 1.00000 | 1/5/2 | no |
| `recall_span48` | `pair_lnh0_2123 - pair_lnh0_2114` | +0.26 pp | [-2.92, +3.44] | +0.19 | 0.85208 | 1.00000 | 1.00000 | 2/3/3 | no |
| `recall_span80` | `pair_2114 - w31_1124` | +14.06 pp | [-5.03, +33.16] | +1.74 | 0.12517 | 0.62587 | 1.00000 | 5/3/0 | no |
| `recall_span80` | `pair_lnh0_2114 - w31_1124` | +12.63 pp | [-4.97, +30.23] | +1.70 | 0.13351 | 0.62587 | 1.00000 | 5/3/0 | no |
| `recall_span80` | `pair_lnh0_2123 - w31_1124` | +12.89 pp | [-5.18, +30.96] | +1.69 | 0.13549 | 0.62587 | 1.00000 | 4/3/1 | no |
| `recall_span80` | `pair_lnh0_2114 - pair_2114` | -1.43 pp | [-4.82, +1.95] | -1.00 | 0.35062 | 0.70123 | 1.00000 | 2/4/2 | no |
| `recall_span80` | `pair_lnh0_2123 - pair_lnh0_2114` | +0.26 pp | [-1.27, +1.79] | +0.40 | 0.69864 | 0.70123 | 1.00000 | 3/2/3 | no |
| `recall_beyond` | `pair_2114 - w31_1124` | +14.13 pp | [-3.78, +32.03] | +1.87 | 0.10433 | 0.52166 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `pair_lnh0_2114 - w31_1124` | +12.89 pp | [-5.35, +31.13] | +1.67 | 0.13862 | 0.52166 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `pair_lnh0_2123 - w31_1124` | +13.15 pp | [-4.46, +30.76] | +1.77 | 0.12081 | 0.52166 | 1.00000 | 5/3/0 | no |
| `recall_beyond` | `pair_lnh0_2114 - pair_2114` | -1.24 pp | [-3.75, +1.28] | -1.16 | 0.28326 | 0.56652 | 1.00000 | 2/4/2 | no |
| `recall_beyond` | `pair_lnh0_2123 - pair_lnh0_2114` | +0.26 pp | [-1.69, +2.21] | +0.32 | 0.76105 | 0.76105 | 1.00000 | 3/3/2 | no |
| `prose_bpb` | `pair_2114 - w31_1124` | -0.2683 | [-0.5028, -0.0337] | -2.70 | 0.03042 | 0.06084 | 0.66928 | 1/7/0 | no |
| `prose_bpb` | `pair_lnh0_2114 - w31_1124` | -0.3118 | [-0.5420, -0.0817] | -3.20 | 0.01499 | 0.04834 | 0.34478 | 0/8/0 | YES |
| `prose_bpb` | `pair_lnh0_2123 - w31_1124` | -0.3134 | [-0.5340, -0.0928] | -3.36 | 0.01209 | 0.04834 | 0.29005 | 0/8/0 | YES |
| `prose_bpb` | `pair_lnh0_2114 - pair_2114` | -0.0436 | [-0.0670, -0.0201] | -4.39 | 0.00319 | 0.01594 | 0.07970 | 0/8/0 | YES |
| `prose_bpb` | `pair_lnh0_2123 - pair_lnh0_2114` | -0.0016 | [-0.0294, +0.0263] | -0.13 | 0.89679 | 0.89679 | 1.00000 | 3/5/0 | no |

### Family B — Retention / Remaining Gap Relative to `early_stage_kv::e2e_k1` (`m = 4` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `early: w31_1124 - e2e_k1` | -8.85 pp | [-38.69, +20.98] | -0.70 | 0.50544 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span16` | `early: pair_2114 - e2e_k1` | +7.94 pp | [-29.12, +45.00] | +0.51 | 0.62786 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span16` | `early: pair_lnh0_2114 - e2e_k1` | +5.60 pp | [-32.84, +44.03] | +0.34 | 0.74062 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span16` | `early: pair_lnh0_2123 - e2e_k1` | +3.91 pp | [-34.89, +42.71] | +0.24 | 0.81865 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span48` | `early: w31_1124 - e2e_k1` | -6.64 pp | [-40.28, +26.99] | -0.47 | 0.65478 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span48` | `early: pair_2114 - e2e_k1` | +7.55 pp | [-29.85, +44.96] | +0.48 | 0.64763 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span48` | `early: pair_lnh0_2114 - e2e_k1` | +6.51 pp | [-32.75, +45.77] | +0.39 | 0.70662 | 1.00000 | 1.00000 | 3/4/1 | no |
| `recall_span48` | `early: pair_lnh0_2123 - e2e_k1` | +6.77 pp | [-31.71, +45.25] | +0.42 | 0.68985 | 1.00000 | 1.00000 | 3/4/1 | no |
| `recall_span80` | `early: w31_1124 - e2e_k1` | -4.43 pp | [-32.62, +23.77] | -0.37 | 0.72141 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_span80` | `early: pair_2114 - e2e_k1` | +9.64 pp | [-24.65, +43.92] | +0.66 | 0.52758 | 1.00000 | 1.00000 | 3/4/1 | no |
| `recall_span80` | `early: pair_lnh0_2114 - e2e_k1` | +8.20 pp | [-27.36, +43.76] | +0.55 | 0.60235 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_span80` | `early: pair_lnh0_2123 - e2e_k1` | +8.46 pp | [-26.66, +43.58] | +0.57 | 0.58660 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_beyond` | `early: w31_1124 - e2e_k1` | -5.53 pp | [-36.37, +25.30] | -0.42 | 0.68404 | 1.00000 | 1.00000 | 3/5/0 | no |
| `recall_beyond` | `early: pair_2114 - e2e_k1` | +8.59 pp | [-27.08, +44.27] | +0.57 | 0.58677 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_beyond` | `early: pair_lnh0_2114 - e2e_k1` | +7.36 pp | [-29.96, +44.67] | +0.47 | 0.65523 | 1.00000 | 1.00000 | 4/4/0 | no |
| `recall_beyond` | `early: pair_lnh0_2123 - e2e_k1` | +7.62 pp | [-29.05, +44.28] | +0.49 | 0.63828 | 1.00000 | 1.00000 | 4/4/0 | no |
| `prose_bpb` | `early: w31_1124 - e2e_k1` | +0.4609 | [+0.2809, +0.6409] | +6.05 | 0.00051 | 0.00205 | 0.01027 | 8/0/0 | YES |
| `prose_bpb` | `early: pair_2114 - e2e_k1` | +0.1926 | [+0.0761, +0.3091] | +3.91 | 0.00582 | 0.01747 | 0.11066 | 7/1/0 | YES |
| `prose_bpb` | `early: pair_lnh0_2114 - e2e_k1` | +0.1491 | [+0.0340, +0.2641] | +3.06 | 0.01825 | 0.03586 | 0.32272 | 7/1/0 | YES |
| `prose_bpb` | `early: pair_lnh0_2123 - e2e_k1` | +0.1475 | [+0.0341, +0.2609] | +3.08 | 0.01793 | 0.03586 | 0.32272 | 7/1/0 | YES |

### Family C — `early_stage_kv` Decoupled Arms vs `tmt0x7+swa` Baselines (`m = 5` per metric)

| Metric | Contrast | Delta | 95% Paired CI | t (df=7) | p_raw | p_holm (per-metric) | p_holm (pooled) | W/L/T | Sig (per-metric) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `recall_span16` | `e2e_k1: early_kv - swa` | +22.01 pp | [-2.00, +46.02] | +2.17 | 0.06689 | 0.13379 | 0.80271 | 5/2/1 | no |
| `recall_span16` | `w31_1124: early_kv - swa` | +14.97 pp | [-5.55, +35.50] | +1.72 | 0.12822 | 0.13379 | 0.80271 | 5/3/0 | no |
| `recall_span16` | `pair_2114 vs swa_1124` | +31.77 pp | [+9.90, +53.64] | +3.44 | 0.01090 | 0.05452 | 0.26172 | 7/1/0 | no |
| `recall_span16` | `pair_lnh0_2114 vs swa_1124` | +29.43 pp | [+6.06, +52.79] | +2.98 | 0.02057 | 0.08230 | 0.47321 | 7/1/0 | no |
| `recall_span16` | `pair_lnh0_2123 vs swa_1124` | +27.73 pp | [+3.95, +51.52] | +2.76 | 0.02819 | 0.08456 | 0.53556 | 6/2/0 | no |
| `recall_span48` | `e2e_k1: early_kv - swa` | +21.48 pp | [-2.26, +45.23] | +2.14 | 0.06968 | 0.13936 | 0.80271 | 7/0/1 | no |
| `recall_span48` | `w31_1124: early_kv - swa` | +14.97 pp | [-5.25, +35.19] | +1.75 | 0.12340 | 0.13936 | 0.80271 | 5/2/1 | no |
| `recall_span48` | `pair_2114 vs swa_1124` | +29.17 pp | [+5.51, +52.82] | +2.92 | 0.02247 | 0.11237 | 0.49442 | 8/0/0 | no |
| `recall_span48` | `pair_lnh0_2114 vs swa_1124` | +28.12 pp | [+2.76, +53.49] | +2.62 | 0.03431 | 0.12793 | 0.57025 | 5/2/1 | no |
| `recall_span48` | `pair_lnh0_2123 vs swa_1124` | +28.39 pp | [+3.25, +53.52] | +2.67 | 0.03198 | 0.12793 | 0.57025 | 6/2/0 | no |
| `recall_span80` | `e2e_k1: early_kv - swa` | +21.35 pp | [-2.37, +45.08] | +2.13 | 0.07081 | 0.14163 | 0.80271 | 7/1/0 | no |
| `recall_span80` | `w31_1124: early_kv - swa` | +15.10 pp | [-3.44, +33.65] | +1.93 | 0.09548 | 0.14163 | 0.80271 | 5/3/0 | no |
| `recall_span80` | `pair_2114 vs swa_1124` | +29.17 pp | [+4.72, +53.61] | +2.82 | 0.02573 | 0.12864 | 0.51455 | 6/2/0 | no |
| `recall_span80` | `pair_lnh0_2114 vs swa_1124` | +27.73 pp | [+3.24, +52.23] | +2.68 | 0.03168 | 0.12864 | 0.57025 | 7/1/0 | no |
| `recall_span80` | `pair_lnh0_2123 vs swa_1124` | +27.99 pp | [+3.11, +52.88] | +2.66 | 0.03247 | 0.12864 | 0.57025 | 6/2/0 | no |
| `recall_beyond` | `e2e_k1: early_kv - swa` | +21.42 pp | [-2.23, +45.06] | +2.14 | 0.06942 | 0.13884 | 0.80271 | 7/1/0 | no |
| `recall_beyond` | `w31_1124: early_kv - swa` | +15.04 pp | [-4.22, +34.30] | +1.85 | 0.10739 | 0.13884 | 0.80271 | 5/3/0 | no |
| `recall_beyond` | `pair_2114 vs swa_1124` | +29.17 pp | [+5.19, +53.15] | +2.88 | 0.02379 | 0.11894 | 0.49954 | 6/2/0 | no |
| `recall_beyond` | `pair_lnh0_2114 vs swa_1124` | +27.93 pp | [+3.06, +52.80] | +2.66 | 0.03267 | 0.12727 | 0.57025 | 6/2/0 | no |
| `recall_beyond` | `pair_lnh0_2123 vs swa_1124` | +28.19 pp | [+3.26, +53.12] | +2.67 | 0.03182 | 0.12727 | 0.57025 | 5/3/0 | no |
| `prose_bpb` | `e2e_k1: early_kv - swa` | -0.0208 | [-0.1689, +0.1273] | -0.33 | 0.74935 | 1.00000 | 1.00000 | 2/6/0 | no |
| `prose_bpb` | `w31_1124: early_kv - swa` | +0.3177 | [+0.1301, +0.5054] | +4.00 | 0.00517 | 0.02583 | 0.12915 | 7/1/0 | YES |
| `prose_bpb` | `pair_2114 vs swa_1124` | +0.0495 | [-0.1173, +0.2162] | +0.70 | 0.50553 | 1.00000 | 1.00000 | 5/3/0 | no |
| `prose_bpb` | `pair_lnh0_2114 vs swa_1124` | +0.0059 | [-0.1657, +0.1775] | +0.08 | 0.93729 | 1.00000 | 1.00000 | 4/4/0 | no |
| `prose_bpb` | `pair_lnh0_2123 vs swa_1124` | +0.0043 | [-0.1582, +0.1668] | +0.06 | 0.95149 | 1.00000 | 1.00000 | 4/4/0 | no |


## Reproducibility & Integrity

- Held-out JSON (outside the git tree, `runs/` untracked): `/var/tmp/tmt-w32-d51-d52-early-kv-bpb/held_out_w32_d51_d52_early_kv_bpb_scaling.json`, SHA-256 `81649acca0011719b3d86a78b50e88fe8904fe3ef4d2b4bdb76476765197dd7f`. Canonical lock: `/var/tmp/tmt-w32-d51-d52-early-kv-bpb/held_out_w32_d51_d52_early_kv_bpb_scaling_62a0d7853533e143.lock`. Single attempt; no rerun.
- Freeze diff: `git diff --binary fdbeb56 -- src/ test/ scripts/ docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` = **`0` bytes**; diff of every other file versus `4fc2db84` (all Wave 26-31 files) = **`0` bytes**; `git ls-files runs` = `0`.
- LF-normalized SHA-256 of the four freeze files:

| File | SHA-256 (LF) |
| --- | --- |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` | `2b9ea7afe95b5b586a8659dc760345706f475e501be1d78854d596a6c08cd4bd` |
| `scripts/run_w32_early_kv_bpb_scaling.py` | `89998bdfdfdf18f1391bcc0c85152399107a63abd15a3a2af26705fdbb6aac14` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` | `d95ad24c43dbf5c33ec4810b487d359e67142a7191166d39f287093fbac87024` |
| `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` | `857ddf08adcd1024169f7d646eacfd1fe119429af204239191e05303a656889c` |

- Full suite on Host R WSL1 `Ubuntu` (gated compiler wrapper + `/var/tmp` MLX cache): pre-freeze `754 passed` (`0` failed, `0` skipped) in `362.60 s`; post-report: `754 passed` (`0` failed, `0` skipped) in `372.87 s`, run with the report file present.
- Commits authored as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`; pushed only to `origin`.

## Post-Audit Remediation Note (`VPS-AUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB`, `83a5633b`)

Closes `3 Medium / 3 Low` findings **without re-running any held-out experiment**. Held-out numbers, every table row, the prereg (`0B` diff vs `fdbeb56d`) and the freeze are unchanged.

- **M1:** the exact-zero cross-stage verifier no longer squares gradients. It now raises on any non-finite (`NaN`/`Inf`) upstream element and takes the elementwise `max(|g|)` (any nonzero element, including `float32(1e-30)`, is a leak). Codex's independent elementwise probe found exact `0.0` upstream gradient on `1,000/1,000` dev steps, consistent with the reported `0 / 1600` leak steps per decoupled cell.
- **M2:** `run_benchmark(mode='held_out')` now requires the pinned lock path, `W32Hyperparams()`, `HELDOUT_SEEDS` and the exact `FOCUSED_CELL_PAIRS` **before** `acquire_heldout_lock`; rejections create no lock.
- **M3:** headline 2 reworded: the `+0.006` / `+0.004` BPB differences are small point differences with `95%` CIs of about `±0.17` BPB; no BPB equivalence margin was preregistered, so "parity" is not claimed.
- **L1:** `resolve_pinned_lock` turns `RuntimeError`/`OSError` from `.resolve()` (e.g. cyclic symlink) into `ValidationError` (CLI `exit 2`) and always requires resolved-path equality in addition to lexical equality (blocks symlink + `..`).
- **L2:** `W/L/T` legend added to the CLI report and here: sign counts of the paired delta (`> 0` / `< 0` / `= 0`); for `prose_bpb` negative is better, so `0/8/0` means BPB improved on all `8` seeds.
- **L3:** the E2E cross-stage sentinel is `None` (`null`) instead of `NaN`; JSON writers use `allow_nan=False` (strict RFC 8259).

No change to model architecture, training step, optimizer, evaluation or statistics code (guardrails, serialization, CLI formatting, tests and docs only). Full suite on Host R WSL1 `Ubuntu`: `759 passed` (`0` failed, `0` skipped; `+5` new tests) in `389.02 s`.

LF SHA-256 (CRLF stripped):

| File | SHA-256 |
| --- | --- |
| this doc before M3/L2 edits and this note (`f01d8a2b`) | `c4e5714190b97afa809cd5cea752be91fd45936d151144af832d6c64e6b48e47` |
| this doc after M3/L2 edits, before this note | `84de17d5b183e682512f3a21cf0a94f96c452f4f9433abf18371012a45688cd0` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` | `4ceaf90287033a8a6de60883a9652c63a43fb18b4e627e9bbf4f88faf9a00456` |
| `scripts/run_w32_early_kv_bpb_scaling.py` | `bb72208ec1d3dddf9070eae94fc81d4c3fd83629b720bde877ce853eecce37dc` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` | `e4e9f4d3f24cabfafbf020be07b8a0000a14073d5a8e1704e0420b5c9f03a740` |

## Post-Audit Remediation Note 2 (`VPS-REAUDIT-CODEX-W32-D51-D52-EARLY-KV-BPB`, `f106371b`)

Closes `1 Medium / 1 Low` finding **without re-running any held-out experiment**. Note 1 is unchanged. Held-out numbers, every table row, the prereg (`0B` diff vs `fdbeb56d`) and the freeze are unchanged.

- **M1:** `run_benchmark(mode='held_out')` now enforces exact Python types AND values on every `W32Hyperparams` field (`type(got) is type(default)` and equal), plus `type(hp) is W32Hyperparams`, `type(s) is int` for every checked seed and `type(workers) is int`, all **before** `acquire_heldout_lock`. `W32Hyperparams(updates=200.0)` (equal but `float`), `updates=True` and similar now raise `ValidationError` without creating any lock file. Regression tests added.
- **L1:** the verifier docstring and the leak error message now say `max upstream |g|` instead of `max upstream sq-norm`. The JSON field `cross_stage_grad_max_sq_norm` **retains its legacy key name for schema compatibility** while recording the elementwise `max(|g|)` (see Note 1, M1), not a squared norm.

No change to model architecture, training step, optimizer, evaluation or statistics code (guardrails, error text, tests and docs only).

Full suite on Host R WSL1 `Ubuntu`: `765 passed` (`0` failed, `0` skipped; `+6` new tests) in `999.27 s`.

LF SHA-256 (CRLF stripped, cut expression `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| this doc before this note (`c3b3e98f`) | `08db994cebe5c122c29e275823e1cca3fcdb090fc185438da2ce9d9e63789625` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `91a15eef1b2538ca374032abddf215d70007a9a00e8591a815e653a0cf4302c5` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `bb72208ec1d3dddf9070eae94fc81d4c3fd83629b720bde877ce853eecce37dc` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `08c8cbea346fe20b40d594a9f39537ffb29e08bb330ae4360fb5ebc6678d7edc` |

## Post-Audit Remediation Note 3 (`VPS-REAUDIT2-CODEX-W32-D51-D52-EARLY-KV-BPB`, `5502161e`)

Closed without re-running held-out (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` changes to model/training/optimizer/eval/stats code). All `114` original table rows and Notes 1-2 are byte-identical.

- **M1a:** `verify_seed_split` called `int(s)` before the exact-`int` check, so `33401.0`, `33401.5` and `"33401"` reached `acquire_heldout_lock`. `verify_seed_split` now rejects non-`tuple`/`list`/`range` containers (including `str`/`bytes`) and requires `type(s) is int` for every element **before** any coercion or cohort check. `run_benchmark(mode='held_out')` validates the raw `seeds` container, exact `int` elements and exact `(str, str)` `cell_pairs` **before** `verify_seed_split` and `acquire_heldout_lock`. All raise `validation.ValidationError`.
- **M1b:** the shallow `type(got) is type(want) and got == want` hyperparameter guard let `eval_spans=(16.0, 48.0, 80.0)` through (`== (16, 48, 80)`). New recursive `_exact_typed_equal(got, want)` checks `type` at every nesting level (`tuple`, `list`, `dict`), rejects `NaN`, and is applied to every `dataclasses.fields(W32Hyperparams)` before `acquire_heldout_lock`.
- **Tests:** adversarial regressions for seeds `33401.0`, `33401.5`, `"33401"`, `True`, `"bad"`, `str`/`bytes` containers, float-seed lists, non-`str` `cell_pairs`, `eval_spans=(16.0, 48.0, 80.0)`, `(16, 48, True)` and list-typed `eval_spans`, each asserting `acquire_calls == 0`, `not canon.exists()` and `not canon.parent.exists()`; plus `_exact_typed_equal` unit tests.

Full suite on Host R WSL1 `Ubuntu`: `781 passed` (`0` failed, `0` skipped; `+16` new tests) in `426.30 s`.

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| this doc before this note (`acc38262`) | `cbeff27dfc2e8657fdc99b6f18bb37edc9098510986f951babb34cd9ed5bdc81` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `06925c9bfc9320b79e3127d9f422e8fc1678eb9d5c7fc07dee8ee49dc40445ca` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `bb72208ec1d3dddf9070eae94fc81d4c3fd83629b720bde877ce853eecce37dc` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `8c2a1eb5941a162f0221524c8dab01eb3957336998479ae3897f00a695d97668` |

## Post-Audit Remediation Note 4 (`VPS-REAUDIT3-CODEX-W32-D51-D52-EARLY-KV-BPB`, `c0097f14`)

Closes `2 Medium / 2 Low` findings **without re-running any held-out experiment** (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` changes to model/training/optimizer/eval/stats code). All `114` original table rows and Notes 1-3 are byte-identical.

- **M1:** `run_benchmark` requires exact `type(cell_pairs) in (tuple, list)` and exact `type(p) in (tuple, list)` with exact `str` elements (subclasses rejected), then materializes an immutable `cell_pairs_snap` once. The frozen-pair check, `backbones`/`regimes` and job construction use only the snapshot, so a caller subclass cannot mutate or drop jobs after validation.
- **M2:** before `acquire_heldout_lock`, `_reject_out_path_lock_collision` rejects any `out_path` (nonexistent or dangling symlink included) that equals, descends from, or is an ancestor of the canonical lock, comparing lexical absolute and `realpath`-resolved forms. The CLI maps `ValidationError` from `run_benchmark` to exit `2`; no lock or temp file is created.
- **L1:** `canonical_lock = resolve_pinned_lock(lock_path)` is now used for acquisition and the payload. `resolve_pinned_lock` rejects any `..` part and any symlink/`ELOOP`/uninspectable component (`os.lstat`) before comparison.
- **L2:** `verify_seed_split` requires exact `type(seeds) in (tuple, list)` (`range` and subclasses rejected), snapshots `tuple(seeds)` first, validates exact `int` on the snapshot and returns it.
- **Tests:** +9 regression tests (mutating `list`/`tuple` subclasses, single-snapshot dispatch, returned canonical lock used, equal/descendant/ancestor/dangling-symlink/chain `out_path` collisions, CLI exit `2`, `..`/symlink/cycle/`ELOOP` lock rejection, seed snapshot).

Full suite on Host R WSL1 `Ubuntu`: `790 passed` (`0` failed, `0` skipped) in `379.14 s`; `test/runtime/test_w32_early_kv_bpb_scaling.py`: `56 passed`.

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| parent doc (`c0097f14`) | `8e33cf55ccef57cf0f6deb710257232a263d059751feef6e517679d38facf0c8` |
| this doc before this note (literal prefix, incl. blank separator line) | `bb15634743095a0ffac21dac669a2c16ac8c0ee4e4be6f5cf4b3f626a1c8945b` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `b36e44e848c6c442c8f4f01db484d4aaa5cb37453bf1efe6e3fc7e9563825345` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (after) | `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `4e2cc6715a7b22bcf8c90c0314127c7a0e4beca6349df9c06d4a7ca2320d7636` |

## Post-Audit Remediation Note 5 (`VPS-REAUDIT4-CODEX-W32-D51-D52-EARLY-KV-BPB`, `1e4f0dec`)

Closes `2 Medium / 1 Low` findings **without re-running any held-out experiment** (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` changes to model/training/optimizer/eval/stats code or `scripts/`). All `114` original table rows and Notes 1-4 are byte-identical.

- **M1:** `run_benchmark` now materializes the immutable `cell_pairs_snap` FIRST (exact `type(cell_pairs) in (tuple, list)`, exact `type(p) in (tuple, list)` while copying) and only THEN validates pair length `== 2` and exact `type(x) is str` on the snapshot. No element type is inspected on a mutable caller container before the copy, so an interleaved equal `str` subclass is caught. Seeds were already validated on the `tuple(seeds)` snapshot (exact `int`).
- **M2:** before `acquire_heldout_lock`, new `_reject_unsafe_out_path` (called from `_reject_out_path_lock_collision` after the lexical/`realpath` non-overlap checks, which are unchanged) rejects any `..` part, any symlink prefix component, any non-`ENOENT` `OSError` (`ENOTDIR`, `ELOOP`) and ANY existing entry at `out_path` via `os.lstat` (a dangling symlink pointing elsewhere included; `Path.exists()` is no longer relied on). `<lock>/../output.json` and non-directory output ancestors exit `2` before any lock exists.
- **L1:** `resolve_pinned_lock` (via `_reject_symlink_components`) treats ONLY `ENOENT` as a missing component; `ENOTDIR` (non-directory ancestor) and any other `OSError` raise `ValidationError` (CLI exit `2`).
- **Tests:** +4 regression tests (snapshot-first interleaving incl. post-snapshot mutation and wrong-length/`str`-subclass pairs; dangling/existing/`..`/symlink-prefix/`ENOTDIR` `out_path` rejection before lock; CLI exit `2` for unsafe `out_path`; `ENOTDIR` lock ancestor via API and CLI).

Full suite on Host R WSL1 `Ubuntu`: `794 passed` (`0` failed, `0` skipped) in `591.05 s`; `test/runtime/test_w32_early_kv_bpb_scaling.py`: `60 passed`.

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| parent doc (`1e4f0dec`) | `12e0a337cec953fc5b206dcee5d2fdce4e84773c493f8de06dd8d169647aab20` |
| this doc before this note (literal prefix, incl. blank separator line) | `6505801a68f98b9410ed9d36899b79b76f9685afe219b0b541f105d40257083c` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `8188d40cf40ca1a6dde34c0786049a894a0b92c5984d748fb297b5d45072103f` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `7e90447b913214010763570dea57825b2e6651ddb3f855332aa9e40ddd3d2936` |

## Post-Audit Remediation Note 6 (`VPS-REAUDIT5-CODEX-W32-D51-D52-EARLY-KV-BPB`, `eb96cb1e`)

Closes `1 Medium / 1 Low` findings **without re-running any held-out experiment** (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` changes to model/training/optimizer/eval/stats code; this commit changes no `scripts/` file; the `114` original table rows and Notes 1-5 are untouched).

- **M1:** `write_json_excl` now uses a short fixed-length sibling temp name (`.w32tmp.<pid>.<time_ns>.<token_hex(4)>.tmp`) independent of `out_path.name`, so a valid 255-byte output basename publishes without `ENAMETOOLONG`. `_reject_unsafe_out_path` no longer stops at the first `ENOENT`: it `os.lstat`s EVERY raw prefix through the final leaf, so any non-`ENOENT` error under a missing directory is rejected pre-lock; `_plain_out_path` also rejects any component over 255 bytes and an empty basename without touching disk. `out_path` is copied ONCE into a fresh plain `Path` (exact `str` or exact plain `Path` only; subclasses rejected) before lock validation, and that value is passed to `write_json_excl`, so a stateful `Path` subclass cannot redirect output after the lock is acquired.
- **L1:** every container check now uses identity (`type(x) is tuple or type(x) is list`) instead of `type(x) in (tuple, list)`, so container subclasses whose metaclass customizes `__eq__` are rejected (`seeds`, `cell_pairs`, inner pairs).
- **Tests:** +5 regression tests (valid 255-byte basename publishes cleanly with full prefix `lstat` coverage; non-`ENOENT` error below a missing directory is still caught; overlong/empty component or leaf rejected pre-lock via API and CLI exit `2`; stateful `Path`/`str` subclass rejected; metaclass-`__eq__` container subclasses rejected).

`test/runtime/test_w32_early_kv_bpb_scaling.py`: `65 passed` on Host R WSL1 `Ubuntu`. Full suite: `798 passed`, `1 failed` (`test/model/test_model.py::test_optimizer_traces_once`, `20 <= 2` optimizer-trace count; unrelated: it does not import any W32 module and fails when run alone in the current `mlx_cpu 0.32.5` venv).

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| parent doc (`eb96cb1e`) | `660cbf3031e11a49b5320ce3f0fa75aa9cc6b2f442acdc543a8896ddc0ab3efa` |
| this doc before this note (literal prefix, incl. blank separator line) | `be17840f2b81f2e5ab8e6649325148614740cb7cada5e091c8d249b90057a1dc` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `2c1e4193bdf25becc07003b044ec3d1153e108dc379ccd2772885bccf1e6b950` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `7c4531b39cb59a4e2be90fb72c8e920e5e706bd4d9c79b0773ae81aaa59434c2` |

## Post-Audit Remediation Note 7 (preemptive hardening after `6a02f204`)

Preemptively closes the `PATH_MAX` sibling-temp, lock-resolver/surrogate and object-identity test gaps **without re-running any held-out experiment** (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` non-W32 file changes vs `fdbeb56d`; `scripts/run_w32_early_kv_bpb_scaling.py` unchanged; `0` changes to model/training/optimizer/eval/stats code; the `114` original table rows and Notes 1-6, i.e. lines `1..303`, are byte-identical to `6a02f204`).

- **Fixed-width temp basename:** `write_json_excl` now names its sibling temp `.w32tmp.<token_hex(8)>` (`8` prefix chars + `16` hex = `24` bytes), independent of PID/time and of `out_path.name`.
- **`PATH_MAX` pre-lock check:** `_PATH_MAX = 4095` (usable bytes, trailing NUL excluded). `_plain_out_path` (called by `_reject_unsafe_out_path`, `_reject_out_path_lock_collision` and `write_json_excl`) checks BOTH the raw and `os.path.abspath` forms of `out_path` AND of its worst-case sibling (`.w32tmp.` + `16` zeros) for `<= 4095` bytes and `<= 255`-byte components; unencodable text (unpaired surrogates) becomes `ValidationError`, never `UnicodeEncodeError`. `_reject_unsafe_out_path` additionally `os.lstat`s every prefix through the sibling leaf (raw and absolute), rejecting any non-`ENOENT` `OSError` (e.g. `ENAMETOOLONG`). A `4095`-byte `out_path` whose sibling exceeds `4095` bytes is rejected before `held_out_w32.lock` or any directory/temp exists (CLI exit `2`).
- **`resolve_pinned_lock`:** same byte/component/surrogate checks (`UnicodeError`/`TypeError`/`ValueError` -> `ValidationError`, including from `resolve()`), and `_reject_symlink_components` no longer stops at the first `ENOENT` (every prefix is scanned; only `ENOENT` is tolerated).
- **Identity:** `run_benchmark` converts `out_path` once via `_plain_out_path` and passes that exact `Path` object to `write_json_excl` (`mode == 'held_out'`); now asserted with `is`.
- **Tests:** `+9` collected tests (fixed-width `.w32tmp.<16hex>` basename; `4095`-byte sibling overflow pre-lock via API and CLI exit `2` with zero lock/dir/temp; sibling `ENAMETOOLONG` `lstat` pre-lock; `4` unpaired-surrogate parametrizations over `out_path` and `lock_path`, API and CLI; lock resolver `PATH_MAX`/component/post-`ENOENT` scan; `run_benchmark -> write_json_excl` object identity `captured_path is validated_path`). No existing assertion was changed.

Verification scope: only `test/runtime/test_w32_early_kv_bpb_scaling.py` was run, on Host R WSL1 `Ubuntu` (gated venv Python, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`) to keep Host R CPU free for active experiments: `74 passed` (`65` before this note). Full-suite (`799+` tests) verification is deferred to the next re-audit natively on Linux VPS, which also avoids the unrelated pre-existing WSL1 `test/model/test_model.py::test_optimizer_traces_once` failure.

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| this doc, lines `1..303` (prefix before this note; equals parent doc `6a02f204`) | `1d2433010c01d1f2616756bb71372097a45b1f9fee93418fd36c6902a85c6441` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `1764e9965b2b7b6e682d0fcc4f95da718a76ee518d8bb0040a4ba67bb5d09814` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `bed4befe23e2266369d014806d8f27ccef60765ac7aa57f2f273f68ae523924e` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03` |
| `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` (unchanged) | `857ddf08adcd1024169f7d646eacfd1fe119429af204239191e05303a656889c` |

## Post-Audit Remediation Note 8 (`VPS-REAUDIT7-CODEX-W32-D51-D52-EARLY-KV-BPB`, `0/0/1/1`)

Closes `1 Medium / 1 Low` findings plus leafless-path handling **without re-running any held-out experiment** (`0` held-out reruns; `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0B` diff vs `fdbeb56d`; `0` non-W32 file changes vs `fdbeb56d`; `scripts/run_w32_early_kv_bpb_scaling.py` unchanged; `0` changes to model/training/optimizer/eval/stats code; the `114` original table rows and Notes 1-7, i.e. lines `1..325`, are byte-identical to `cfb11cab`).

- **M1:** `write_json_excl` now tracks `created_tmp = False` and sets it `True` only after `os.open(tmp, O_CREAT | O_EXCL | O_WRONLY)` succeeds; the `finally` unlinks the temp only when `created_tmp` is `True`, so a `FileExistsError` temp collision never unlinks a pre-existing file. A leafless `out_path` (`Path('.')`, `Path('/')`) raises `ValidationError` (never `ValueError`) from both `_reject_unsafe_out_path` / `_plain_out_path` and `write_json_excl`, before `with_name` is reached.
- **L1:** `_byte_len` first runs `text.encode('utf-8', errors='strict')`, so EVERY surrogate (`U+D800`..`U+DFFF`, including the `U+DC80`..`U+DCFF` range Linux `os.fsencode` accepts via `surrogateescape`) raises `ValidationError`. This covers output preflight, `_reject_out_path_lock_collision`, `write_json_excl`, `resolve_pinned_lock`, `run_benchmark`, and CLI exit `2` without traceback.
- **Tests:** `+9` collected tests (`83` total, `74` before): `\ud800`/`\udc80`/`\udcff`/`\udfff` x preflight, resolver and CLI (`4`); leafless `Path('.')`/`Path('/')`/`'.'`/`'/'` (`4`); temp-collision test (real `O_EXCL` collision and mocked `os.open` raising `FileExistsError`: `os.unlink` never called, pre-existing file intact) (`1`). No existing assertion was changed.

Verification scope: only `test/runtime/test_w32_early_kv_bpb_scaling.py` was run, on Host R WSL1 `Ubuntu` (gated venv Python, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`): `83 passed in 17.86s`. Full-suite (`810+` tests) verification is deferred to the next re-audit natively on Linux VPS.

LF SHA-256 (CRLF stripped, `tr -d '\r' < FILE | sha256sum`):

| File | SHA-256 |
| --- | --- |
| this doc, lines `1..325` (prefix before this note; equals parent doc `cfb11cab`) | `2999afdbf560c138a7163a0f8c6250e5b03241fc16deb0d048e6eb05f22b92d3` |
| `src/tmt/runtime/w32_early_kv_bpb_scaling.py` (after) | `24b3b65fc916a9b6dbd6d0cb112829456a41c612a6adda345013ce8538b5f946` |
| `test/runtime/test_w32_early_kv_bpb_scaling.py` (after) | `a72bbaae4e8ab899e1a1d523a40e6119fbbb9647a633fe162d2b9c010e96e40a` |
| `scripts/run_w32_early_kv_bpb_scaling.py` (unchanged) | `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03` |
| `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` (unchanged) | `857ddf08adcd1024169f7d646eacfd1fe119429af204239191e05303a656889c` |
