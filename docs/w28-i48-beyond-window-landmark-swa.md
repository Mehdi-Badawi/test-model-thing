# Wave 28 (`I#48` × `I#10`): Dilated/Landmark Causal SWA vs the Beyond-Window Recall Wall

## Executive Summary

Wave 26 left a wall: no arm exceeded `51.1%` recall beyond a dense `W = 24` window. Wave 28 asks whether a strictly causal, `O(T)` bounded-tap block (`DilatedCausalSWABlock`, `dilated_swa`) with the **same** budget (24 causal taps, same heads, same parameters as the dense block) but taps spread out to lag `128` can break it. Five parameter-matched arms (spread `0.68%`) were trained to identical token/update budgets and evaluated once on fresh held-out seeds `(27001, 27012, 27023, 27034, 27045)` (`n = 5`, paired Student-*t* `df = 4`, Holm within each metric family of 6 comparisons). Chance is `25%`.

**Key held-out findings:**

1. **The wall is not broken.** The preregistered criterion (`tmt0_multiscalex3+dilated_swa` beats `tmt0_multiscalex3+swa` on mean beyond-window recall with Holm `p < 0.05` and mean `> 55%`) **fails**: `52.97%` vs `52.92%` (`+0.05 pp`, `p_holm = 1.00`). Every long-memory arm sits at `~50–54%` beyond the window.
2. **Dilation helps a narrow-trunk model past the window, at a large in-window cost.** `tmt0x3+dilated_swa` vs dense `tmt0x3+swa`: mean beyond-window recall `+18.4 pp` (`52.3%` vs `34.0%`, `p_holm = 0.038`), @128 `+21.7 pp` (`p_holm = 0.016`); @48 `+14.4 pp` is not significant after Holm (`p_holm = 0.135`). In-window @16 falls `−41.7 pp` (`97.3% → 55.6%`, `p_holm = 0.0002`).
3. **No additive benefit over a multi-timescale trunk.** The multi-timescale dense arm already reaches `52.9%` beyond; adding dilation to it changes nothing (`+0.05 pp`), and a multi-timescale trunk adds nothing over a narrow trunk under dilation (`+0.6 pp`, `p_holm = 1.0`). The dilated and multi-timescale arms reach the same ceiling by different means.
4. **Recall is not exact-lag retrieval.** Off-lattice odd spans (@51/75/99) score the same as the main spans (`53.7%` for `tmt0x3+dilated_swa` vs `52.3%`), and the schedule has no tap at lags `16/48/80`, so the gain is not an aliasing artifact. It also means the block is not doing the sharp lag-addressed lookup that gives `97%` in-window.
5. **Costs.** Training throughput `−316 / −371 tok/s` (about `−10% / −12%`, `p_holm < 0.001`) vs the dense counterparts. Prose BPB is unchanged for the narrow trunk (`+0.000`) and not significantly different for the multiscale trunk (`−0.032`, `p_holm = 0.61`).

## Design

- **Block** (`src/tmt/model/dilated.py`): token `t` attends to `t − lag` for a fixed sorted lag schedule (lag `0` = itself), `<= 24` taps, 2-tap key, learned per-tap bias, residual FFN. Same parameters as `CausalSWABlock(W=24)` (verified). Causality by construction (non-negative lags) and tested: exactly `0.0` future-token leakage in both step and batched paths; an exact influence-set test shows position `j` affects `t` only if `t − j` is a tap lag or a tap lag `+ 1` (the key predecessor); per-token attention support `<= 24`; batched vs step parity `<= 1e-5`. The batched forward costs `O(B·T·taps)` (no `T × T` scores). The runtime cache holds `max_lag + 2 = 130` vectors, but only the 24 gathered rows are projected and attended.
- **Schedule** (dev-calibrated, see prereg): `geometric` = `0..7, 8, 10, 12, 14, 17, 20, 24, 29, 35, 42, 51, 61, 73, 88, 106, 128`.
- **Arms/protocol:** see `docs/w28-i48-beyond-window-landmark-swa-prereg.md` (committed in the freeze commit). Training spans are uniform `U[8, 128]` with a `0.4` curriculum, `800` updates.
- **Existing files:** no pre-existing file was edited. Wave 26 files, `i48_benchmark.py` and `blocks.py` are untouched. `w28_benchmark.forward_logits` handles `tmt0` + `dilated_swa` and defers to the Wave 25/26 code otherwise.

## Dev Calibration (seeds `11, 22, 33` only)

The selection rule (highest dev mean recall over `{16, 48, 80, 128}` for `tmt0x3+dilated_swa`) was fixed in this session before the dev runs; there is no external timestamp. Results are in the prereg doc; `geometric` won (`57.8` vs `55.1 / 54.3 / 54.2`). Dev rounds used `800` updates at default hyperparameters. No other hyperparameter was tuned. A full 5-arm dev run at the frozen commit was **not** performed (time).

## Frozen Held-Out Results (`(27001, 27012, 27023, 27034, 27045)`)

Executed **once** on freeze commit `7fd0172cc4437e259f7cec13b9e905716ecb7adb` (`runs/held_out_w28_i48_beyond_window_dilated_swa.json`, wall `2,129.5 s`, `5` workers, `O_EXCL` lock consumed, exact-cohort guard enforced). The host (Host R WSL1 CPU, MLX) was shared with an unrelated benchmark job, so absolute tok/s are load-dependent; within-seed arm ratios are comparable (arms run sequentially per seed). Eval tok/s (step-by-step prose scoring) is noisy. Tables below are generated verbatim by `scripts/w28_report.py runs/held_out_w28_i48_beyond_window_dilated_swa.json --per-seed`.

### Parameter parity

| Arm | Block stack | dim | Params | Delta vs min |
| --- | --- | ---: | ---: | ---: |
| `tmt0` | tmt0 + tmt0 + tmt0 + tmt0 | 56 | 42,257 | +0.00% |
| `tmt0x3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `tmt0_multiscalex3+swa` | tmt0 + tmt0 + tmt0 + swa | 48 | 42,545 | +0.68% |
| `tmt0x3+dilated_swa` | tmt0 + tmt0 + tmt0 + dilated_swa | 48 | 42,545 | +0.68% |
| `tmt0_multiscalex3+dilated_swa` | tmt0 + tmt0 + tmt0 + dilated_swa | 48 | 42,545 | +0.68% |

Parameter spread: **0.68%**; seeds [27001, 27012, 27023, 27034, 27045]; wall 2129.5s; workers 5.

Dilated tap schedule `geometric` (24 causal taps, max lag 128): `[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20, 24, 29, 35, 42, 51, 61, 73, 88, 106, 128]`

### Aggregate 4-choice recall (mean ± SD over 5 seeds; chance 25%)

| Arm | recall @16 | recall @48 | recall @80 | recall @128 | recall @51 | recall @75 | recall @99 | beyond (@48/80/128) | off-lattice (@51/75/99) | Prose BPB | Train tok/s | Eval tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 26.25 ± 3.77% | 22.81 ± 3.24% | 24.38 ± 2.24% | 27.97 ± 5.13% | 25.78 ± 5.85% | 27.81 ± 3.20% | 25.31 ± 1.52% | 25.05 ± 2.68% | 26.30 ± 2.31% | 0.312 ± 0.003 | 3,155 ± 64 | 576 ± 34 |
| `tmt0x3+swa` | 97.34 ± 4.23% | 35.78 ± 7.94% | 33.75 ± 7.38% | 32.34 ± 7.71% | 38.12 ± 10.57% | 34.38 ± 5.71% | 34.06 ± 7.55% | 33.96 ± 7.34% | 35.52 ± 6.60% | 0.343 ± 0.031 | 3,223 ± 42 | 343 ± 5 |
| `tmt0_multiscalex3+swa` | 58.59 ± 11.12% | 52.81 ± 3.43% | 53.28 ± 4.76% | 52.66 ± 3.69% | 53.59 ± 3.43% | 49.84 ± 2.84% | 52.81 ± 3.15% | 52.92 ± 2.81% | 52.08 ± 1.81% | 0.472 ± 0.038 | 3,187 ± 21 | 336 ± 21 |
| `tmt0x3+dilated_swa` | 55.62 ± 4.15% | 50.16 ± 4.67% | 52.81 ± 3.01% | 54.06 ± 6.93% | 56.72 ± 2.57% | 50.78 ± 4.35% | 53.44 ± 3.61% | 52.34 ± 3.64% | 53.65 ± 1.29% | 0.343 ± 0.034 | 2,907 ± 22 | 216 ± 14 |
| `tmt0_multiscalex3+dilated_swa` | 55.78 ± 6.34% | 52.50 ± 5.16% | 53.12 ± 5.92% | 53.28 ± 5.70% | 55.47 ± 5.21% | 51.09 ± 3.01% | 51.88 ± 4.61% | 52.97 ± 3.69% | 52.81 ± 2.34% | 0.440 ± 0.028 | 2,815 ± 52 | 405 ± 98 |

### `recall_span16` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - chance` | +72.34 | [+67.09, +77.59] | [+63.64, +81.05] | +38.253 | <0.00001 | 0.00001 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - chance` | +30.63 | [+25.47, +35.78] | [+22.62, +38.63] | +16.506 | 0.00008 | 0.00032 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +30.78 | [+22.91, +38.65] | [+19.56, +42.01] | +10.861 | 0.00041 | 0.00122 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +33.59 | [+19.79, +47.40] | [+16.22, +50.97] | +6.757 | 0.00250 | 0.00500 | Yes | 5/0/0 |
| `tmt0 - chance` | +1.25 | [−3.43, +5.93] | [−3.43, +5.93] | +0.741 | 0.49973 | 0.49973 | No | 2/3/0 |

### `recall_span48` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +27.81 | [+23.55, +32.07] | [+20.75, +34.88] | +18.120 | 0.00005 | 0.00027 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - chance` | +25.16 | [+19.36, +30.95] | [+16.15, +34.16] | +12.051 | 0.00027 | 0.00109 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +27.50 | [+21.09, +33.91] | [+18.35, +36.65] | +11.907 | 0.00029 | 0.00109 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +10.78 | [+0.93, +20.64] | [−1.63, +23.19] | +3.038 | 0.03849 | 0.07699 | No | 4/0/1 |
| `tmt0 - chance` | −2.19 | [−6.21, +1.84] | [−6.21, +1.84] | -1.510 | 0.20564 | 0.20564 | No | 1/4/0 |

### `recall_span51` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - chance` | +31.72 | [+28.53, +34.91] | [+26.43, +37.01] | +27.625 | 0.00001 | 0.00005 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +28.59 | [+24.33, +32.86] | [+21.97, +35.22] | +18.629 | 0.00005 | 0.00020 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +30.47 | [+24.00, +36.94] | [+21.24, +39.70] | +13.073 | 0.00020 | 0.00059 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +13.12 | [−0.00, +26.25] | [−3.40, +29.65] | +2.775 | 0.05005 | 0.10010 | No | 5/0/0 |
| `tmt0 - chance` | +0.78 | [−6.48, +8.04] | [−6.48, +8.04] | +0.299 | 0.77997 | 0.77997 | No | 3/2/0 |

### `recall_span75` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +24.84 | [+21.32, +28.37] | [+19.00, +30.69] | +19.572 | 0.00004 | 0.00020 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +26.09 | [+22.36, +29.83] | [+20.29, +31.89] | +19.413 | 0.00004 | 0.00020 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - chance` | +25.78 | [+20.38, +31.18] | [+18.08, +33.49] | +13.253 | 0.00019 | 0.00056 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +9.38 | [+2.28, +16.47] | [+0.44, +18.31] | +3.669 | 0.02142 | 0.04284 | Yes | 5/0/0 |
| `tmt0 - chance` | +2.81 | [−1.16, +6.79] | [−1.16, +6.79] | +1.964 | 0.12100 | 0.12100 | No | 4/1/0 |

### `recall_span80` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - chance` | +27.81 | [+24.08, +31.54] | [+21.62, +34.00] | +20.692 | 0.00003 | 0.00016 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - chance` | +28.28 | [+22.36, +34.20] | [+19.09, +37.48] | +13.272 | 0.00019 | 0.00075 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +28.12 | [+20.77, +35.48] | [+17.63, +38.62] | +10.616 | 0.00045 | 0.00134 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +8.75 | [−0.41, +17.91] | [−2.78, +20.28] | +2.652 | 0.05688 | 0.11376 | No | 5/0/0 |
| `tmt0 - chance` | −0.62 | [−3.40, +2.15] | [−3.40, +2.15] | -0.625 | 0.56604 | 0.56604 | No | 2/3/0 |

### `recall_span99` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +27.81 | [+23.90, +31.73] | [+21.32, +34.31] | +19.717 | 0.00004 | 0.00020 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - chance` | +28.44 | [+23.96, +32.91] | [+21.48, +35.39] | +17.636 | 0.00006 | 0.00024 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +26.88 | [+21.15, +32.60] | [+18.71, +35.04] | +13.039 | 0.00020 | 0.00060 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +9.06 | [−0.31, +18.43] | [−2.73, +20.86] | +2.685 | 0.05492 | 0.10984 | No | 5/0/0 |
| `tmt0 - chance` | +0.31 | [−1.58, +2.20] | [−1.58, +2.20] | +0.459 | 0.67018 | 0.67018 | No | 3/2/0 |

### `recall_span128` vs 25% chance floor (df=4, Holm over 5 arms)

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+swa - chance` | +27.66 | [+23.08, +32.24] | [+20.06, +35.25] | +16.762 | 0.00007 | 0.00037 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - chance` | +28.28 | [+21.21, +35.36] | [+17.29, +39.28] | +11.098 | 0.00038 | 0.00150 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - chance` | +29.06 | [+20.46, +37.67] | [+16.79, +41.34] | +9.376 | 0.00072 | 0.00216 | Yes | 5/0/0 |
| `tmt0x3+swa - chance` | +7.34 | [−2.22, +16.91] | [−4.70, +19.39] | +2.131 | 0.10011 | 0.20022 | No | 4/1/0 |
| `tmt0 - chance` | +2.97 | [−3.41, +9.34] | [−3.41, +9.34] | +1.293 | 0.26570 | 0.26570 | No | 3/1/1 |

### In-window recall @16 (pp, higher better): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+swa - tmt0` | +71.09 | [+65.74, +76.45] | [+61.73, +80.45] | +36.845 | <0.00001 | 0.00002 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | −41.72 | [−47.60, −35.83] | [−51.48, −31.96] | -19.684 | 0.00004 | 0.00020 | Yes | 0/5/0 |
| `tmt0x3+dilated_swa - tmt0` | +29.38 | [+21.94, +36.81] | [+17.82, +40.93] | +10.964 | 0.00039 | 0.00157 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | −38.75 | [−57.38, −20.12] | [−65.33, −12.17] | -5.775 | 0.00446 | 0.01339 | Yes | 0/5/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | −2.81 | [−16.91, +11.29] | [−20.56, +14.94] | -0.554 | 0.60923 | 1.00000 | No | 3/2/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +0.16 | [−4.31, +4.62] | [−4.31, +4.62] | +0.097 | 0.92730 | 1.00000 | No | 2/3/0 |

### Beyond-window recall @48 (pp): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | +27.34 | [+23.59, +31.10] | [+20.78, +33.91] | +20.207 | 0.00004 | 0.00021 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +17.03 | [+3.50, +30.57] | [−5.41, +39.48] | +3.493 | 0.02504 | 0.12522 | No | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +14.37 | [+1.79, +26.96] | [−5.18, +33.93] | +3.171 | 0.03381 | 0.13524 | No | 5/0/0 |
| `tmt0x3+swa - tmt0` | +12.97 | [+0.96, +24.98] | [−4.17, +30.10] | +2.998 | 0.04002 | 0.13524 | No | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +2.34 | [−3.01, +7.70] | [−4.40, +9.09] | +1.215 | 0.29129 | 0.58259 | No | 3/1/1 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | −0.31 | [−3.27, +2.65] | [−3.27, +2.65] | -0.293 | 0.78388 | 0.78388 | No | 2/3/0 |

### Beyond-window recall @80 (pp): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | +28.44 | [+22.59, +34.28] | [+18.23, +38.65] | +13.509 | 0.00017 | 0.00104 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +19.06 | [+8.01, +30.11] | [+0.74, +37.39] | +4.789 | 0.00872 | 0.04359 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +19.53 | [+5.44, +33.62] | [−2.37, +41.43] | +3.848 | 0.01833 | 0.07331 | No | 5/0/0 |
| `tmt0x3+swa - tmt0` | +9.38 | [−0.37, +19.12] | [−4.53, +23.28] | +2.670 | 0.05581 | 0.16742 | No | 4/1/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +0.31 | [−3.72, +4.35] | [−4.77, +5.39] | +0.215 | 0.84025 | 1.00000 | No | 3/2/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | −0.16 | [−4.78, +4.47] | [−4.78, +4.47] | -0.094 | 0.92973 | 1.00000 | No | 2/3/0 |

### Deep beyond-window recall @128 (pp): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | +26.09 | [+19.42, +32.77] | [+14.44, +37.75] | +10.859 | 0.00041 | 0.00245 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +21.72 | [+12.23, +31.21] | [+5.98, +37.46] | +6.354 | 0.00314 | 0.01572 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +20.31 | [+10.14, +30.49] | [+4.50, +36.12] | +5.543 | 0.00518 | 0.02072 | Yes | 5/0/0 |
| `tmt0x3+swa - tmt0` | +4.38 | [−6.70, +15.45] | [−11.42, +20.17] | +1.097 | 0.33425 | 1.00000 | No | 3/2/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | −0.78 | [−3.06, +1.49] | [−3.65, +2.08] | -0.953 | 0.39435 | 1.00000 | No | 1/4/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | +0.62 | [−2.47, +3.72] | [−2.47, +3.72] | +0.560 | 0.60529 | 1.00000 | No | 3/2/0 |

### Mean beyond-window recall (@48, @80, @128) (pp): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | +27.29 | [+22.87, +31.71] | [+19.57, +35.01] | +17.150 | 0.00007 | 0.00041 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +18.39 | [+8.15, +28.62] | [+1.41, +35.36] | +4.988 | 0.00756 | 0.03778 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +18.96 | [+6.71, +31.21] | [−0.07, +37.99] | +4.298 | 0.01267 | 0.05067 | No | 5/0/0 |
| `tmt0x3+swa - tmt0` | +8.91 | [−1.80, +19.61] | [−6.37, +24.18] | +2.309 | 0.08210 | 0.24631 | No | 4/1/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +0.62 | [−2.48, +3.73] | [−3.29, +4.54] | +0.559 | 0.60623 | 1.00000 | No | 3/2/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | +0.05 | [−2.57, +2.67] | [−2.57, +2.67] | +0.055 | 0.95865 | 1.00000 | No | 3/2/0 |

### Mean off-lattice diagnostic recall (@51, @75, @99) (pp): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (pp) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | +27.34 | [+23.81, +30.88] | [+21.17, +33.52] | +21.478 | 0.00003 | 0.00017 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +16.56 | [+9.69, +23.44] | [+5.17, +27.96] | +6.691 | 0.00260 | 0.01298 | Yes | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +18.12 | [+9.38, +26.87] | [+4.54, +31.71] | +5.757 | 0.00452 | 0.01806 | Yes | 5/0/0 |
| `tmt0x3+swa - tmt0` | +9.22 | [+1.48, +16.96] | [−1.83, +20.26] | +3.306 | 0.02977 | 0.08930 | No | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | −0.83 | [−2.37, +0.71] | [−2.77, +1.11] | -1.502 | 0.20755 | 0.41510 | No | 1/4/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | +0.73 | [−1.48, +2.94] | [−1.48, +2.94] | +0.916 | 0.41141 | 0.41510 | No | 3/2/0 |

### Streaming prose BPB (lower better): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (BPB) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +0.097 | [+0.044, +0.150] | [+0.005, +0.190] | +5.095 | 0.00701 | 0.04203 | Yes | 5/0/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | +0.129 | [+0.054, +0.204] | [+0.005, +0.254] | +4.771 | 0.00883 | 0.04416 | Yes | 5/0/0 |
| `tmt0x3+swa - tmt0` | +0.031 | [−0.004, +0.066] | [−0.023, +0.085] | +2.459 | 0.06973 | 0.27893 | No | 5/0/0 |
| `tmt0x3+dilated_swa - tmt0` | +0.031 | [−0.015, +0.077] | [−0.034, +0.096] | +1.883 | 0.13288 | 0.39865 | No | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | −0.032 | [−0.106, +0.043] | [−0.126, +0.062] | -1.177 | 0.30460 | 0.60921 | No | 1/4/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | +0.000 | [−0.072, +0.073] | [−0.072, +0.073] | +0.006 | 0.99581 | 0.99581 | No | 2/3/0 |

### Training throughput (tok/s): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0x3+swa` | −315.9 | [−341.8, −289.9] | [−361.2, −270.5] | -33.812 | <0.00001 | 0.00003 | Yes | 0/5/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | −371.1 | [−447.3, −294.9] | [−497.4, −244.7] | -13.520 | 0.00017 | 0.00087 | Yes | 0/5/0 |
| `tmt0x3+dilated_swa - tmt0` | −247.3 | [−303.8, −190.8] | [−335.1, −159.5] | -12.147 | 0.00026 | 0.00105 | Yes | 0/5/0 |
| `tmt0x3+swa - tmt0` | +68.5 | [+21.9, +115.2] | [+1.9, +135.2] | +4.076 | 0.01514 | 0.04543 | Yes | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | −92.0 | [−181.1, −2.9] | [−204.1, +20.2] | -2.867 | 0.04560 | 0.09121 | No | 1/4/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | −36.8 | [−101.7, +28.1] | [−101.7, +28.1] | -1.573 | 0.19081 | 0.19081 | No | 1/4/0 |

### Streaming eval throughput (tok/s): paired Student-t (df=4) with Holm over 6 comparisons

| Comparison | Mean Diff (tok/s) | 95% Paired CI | Holm-Adjusted CI | t | p_raw | p_holm | Sig | W/L/T |
| --- | ---: | --- | --- | ---: | ---: | ---: | :---: | :---: |
| `tmt0x3+dilated_swa - tmt0` | −359.9 | [−412.6, −307.2] | [−452.0, −267.8] | -18.966 | 0.00005 | 0.00027 | Yes | 0/5/0 |
| `tmt0x3+dilated_swa - tmt0x3+swa` | −127.3 | [−146.5, −108.1] | [−159.1, −95.5] | -18.416 | 0.00005 | 0.00027 | Yes | 0/5/0 |
| `tmt0x3+swa - tmt0` | −232.6 | [−279.1, −186.2] | [−304.8, −160.4] | -13.900 | 0.00016 | 0.00062 | Yes | 0/5/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0x3+dilated_swa` | +188.9 | [+51.5, +326.2] | [−7.1, +384.9] | +3.816 | 0.01884 | 0.05651 | No | 5/0/0 |
| `tmt0_multiscalex3+dilated_swa - tmt0_multiscalex3+swa` | +69.0 | [−65.6, +203.5] | [−100.4, +238.4] | +1.423 | 0.22777 | 0.45553 | No | 3/2/0 |
| `tmt0_multiscalex3+swa - tmt0x3+swa` | −7.4 | [−40.0, +25.2] | [−40.0, +25.2] | -0.630 | 0.56298 | 0.56298 | No | 2/3/0 |

### Per-seed

| Seed | Arm | @16 | @48 | @80 | @128 | @51 | @75 | @99 | BPB | train tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27001 | `tmt0` | 23.44% | 24.22% | 25.78% | 26.56% | 27.34% | 22.66% | 25.78% | 0.312 | 3,181 |
| 27001 | `tmt0x3+swa` | 89.84% | 43.75% | 43.75% | 40.62% | 54.69% | 37.50% | 39.84% | 0.353 | 3,225 |
| 27001 | `tmt0_multiscalex3+swa` | 76.56% | 50.78% | 46.88% | 49.22% | 58.59% | 50.78% | 51.56% | 0.498 | 3,213 |
| 27001 | `tmt0x3+dilated_swa` | 52.34% | 49.22% | 49.22% | 50.00% | 59.38% | 46.88% | 51.56% | 0.320 | 2,905 |
| 27001 | `tmt0_multiscalex3+dilated_swa` | 54.69% | 49.22% | 45.31% | 48.44% | 63.28% | 48.44% | 45.31% | 0.459 | 2,788 |
| 27012 | `tmt0` | 28.12% | 18.75% | 21.88% | 22.66% | 23.44% | 27.34% | 24.22% | 0.315 | 3,141 |
| 27012 | `tmt0x3+swa` | 99.22% | 42.19% | 37.50% | 32.03% | 40.62% | 28.91% | 35.94% | 0.374 | 3,182 |
| 27012 | `tmt0_multiscalex3+swa` | 60.16% | 49.22% | 56.25% | 50.78% | 54.69% | 46.09% | 56.25% | 0.466 | 3,203 |
| 27012 | `tmt0x3+dilated_swa` | 60.16% | 45.31% | 57.03% | 54.69% | 59.38% | 50.00% | 53.91% | 0.323 | 2,893 |
| 27012 | `tmt0_multiscalex3+dilated_swa` | 65.62% | 50.00% | 61.72% | 53.12% | 55.47% | 51.56% | 55.47% | 0.434 | 2,825 |
| 27023 | `tmt0` | 32.03% | 22.66% | 27.34% | 25.00% | 28.12% | 28.12% | 23.44% | 0.311 | 3,049 |
| 27023 | `tmt0x3+swa` | 99.22% | 25.00% | 26.56% | 21.09% | 32.81% | 28.91% | 26.56% | 0.312 | 3,181 |
| 27023 | `tmt0_multiscalex3+swa` | 46.88% | 54.69% | 58.59% | 50.00% | 49.22% | 49.22% | 48.44% | 0.509 | 3,170 |
| 27023 | `tmt0x3+dilated_swa` | 52.34% | 46.88% | 53.12% | 44.53% | 53.91% | 46.88% | 55.47% | 0.329 | 2,880 |
| 27023 | `tmt0_multiscalex3+dilated_swa` | 50.00% | 53.91% | 54.69% | 46.88% | 50.00% | 47.66% | 50.78% | 0.397 | 2,901 |
| 27034 | `tmt0` | 23.44% | 21.09% | 24.22% | 29.69% | 32.81% | 30.47% | 27.34% | 0.313 | 3,199 |
| 27034 | `tmt0x3+swa` | 98.44% | 37.50% | 34.38% | 38.28% | 35.94% | 42.19% | 42.19% | 0.367 | 3,271 |
| 27034 | `tmt0_multiscalex3+swa` | 53.91% | 51.56% | 50.00% | 56.25% | 52.34% | 53.91% | 52.34% | 0.412 | 3,167 |
| 27034 | `tmt0x3+dilated_swa` | 60.16% | 52.34% | 50.78% | 60.94% | 56.25% | 57.03% | 48.44% | 0.340 | 2,931 |
| 27034 | `tmt0_multiscalex3+dilated_swa` | 57.81% | 48.44% | 51.56% | 58.59% | 51.56% | 54.69% | 50.78% | 0.470 | 2,797 |
| 27045 | `tmt0` | 24.22% | 27.34% | 22.66% | 35.94% | 17.19% | 30.47% | 25.78% | 0.307 | 3,203 |
| 27045 | `tmt0x3+swa` | 100.00% | 30.47% | 26.56% | 29.69% | 26.56% | 34.38% | 25.78% | 0.309 | 3,259 |
| 27045 | `tmt0_multiscalex3+swa` | 55.47% | 57.81% | 54.69% | 57.03% | 53.12% | 49.22% | 55.47% | 0.475 | 3,179 |
| 27045 | `tmt0x3+dilated_swa` | 53.12% | 57.03% | 53.91% | 60.16% | 54.69% | 53.12% | 57.81% | 0.403 | 2,928 |
| 27045 | `tmt0_multiscalex3+dilated_swa` | 50.78% | 60.94% | 52.34% | 59.38% | 57.03% | 53.12% | 57.03% | 0.441 | 2,766 |


## Honest Trade-Offs, Nulls & Limitations

1. **Headline hypothesis not confirmed.** Dilation does not push beyond-window recall past the `~53%` ceiling already reached by a multi-timescale trunk with a dense window. The best arms score `52.3–53.0%` mean beyond-window, versus Wave 26's `51.1%` best; differences among the three `~53%` arms are within noise (paired CIs about `±3 pp`).
2. **The in-window versus far-span tradeoff is steep.** Spreading the taps removes the dense lag-`16` tap: @16 drops from `97.3%` to `55.6%` for the narrow trunk. Multi-scale trunks already give up in-window recall (`58.6%`), so dilation costs them nothing measurable (`−2.8 pp`, `p_holm = 1`).
3. **The narrow-trunk gain is a flat, partial recall.** It lifts beyond recall from the dense arm's `34%` to `52%` and is flat across `48/80/128` and off-lattice spans. That is consistent with partial recall rather than lag-addressed lookup.
4. **One schedule family, one budget.** Only four schedules were compared on dev, at one training budget. A longer budget, content-addressed (not lag-addressed) landmarks, or a state with real binding capacity (the `gdn` direction suggested in Wave 26) were not tested. The optional 6th `gdn`/`tmt1` + dilated arm was not run.
5. **Selection caveat.** `geometric` has an exact lag-`128` tap, which probably helped it win the 4-span dev mean (`65.6%` @128 on dev); on held-out @128 it is not significantly better than the multi-scale dense arm (`+1.4 pp`).
6. **Throughput.** Dilated training is `~10–12%` slower (gather-based attention on CPU); no claim about accelerators.
7. **Prose BPB** uses a small synthetic prose set (`8` docs) and is not comparable to general-language BPB.

## Reproduce

```bash
git checkout 7fd0172cc4437e259f7cec13b9e905716ecb7adb
bash scripts/w28_run.sh held_out runs/held_out_w28_i48_beyond_window_dilated_swa.json --workers 5   # O_EXCL lock; a second attempt is refused
python scripts/w28_report.py runs/held_out_w28_i48_beyond_window_dilated_swa.json --per-seed
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

## Frozen Artifacts & SHA-256 Digests

- **Freeze commit:** `7fd0172cc4437e259f7cec13b9e905716ecb7adb` (full compiled CPU pytest at freeze: `199 passed`, 0 failures, 0 skips).
- **Post-freeze diff:** `git diff --binary 7fd0172cc4437e259f7cec13b9e905716ecb7adb..HEAD -- src/ test/ scripts/` is `0` bytes; only this document was added after the freeze.
- **Digest convention:** LF-normalized git-blob SHA-256, `git show 7fd0172cc4437e259f7cec13b9e905716ecb7adb:<path> | sha256sum` (`scripts/w28_digests.sh`). `runs/` artifacts are gitignored and hashed as stored on disk.

| Path | SHA-256 |
| --- | --- |
| `src/tmt/model/dilated.py` | `c219694d9a6cb6af0a4aed990aa73589238bb68c6c9f1a5f34b46df9fc683648` |
| `src/tmt/runtime/w28_benchmark.py` | `f02aaff8b3e59741ae35e65d2e419b83abcbf86603b101c79033097f3badded3` |
| `test/model/test_dilated_swa.py` | `b2fce2f742c90869d1ac061a0b19a07cf6e15ee1e6832de54bd618e442285303` |
| `test/runtime/test_w28_benchmark.py` | `2cf5c2a20c38f8b12a3ef03b27ee72cdc42a19c7fe268d4c587e579a9f64ee96` |
| `scripts/w28_run.sh` | `c26befd5f27ce008ff38e8be6272d2ee021e33a9fbd5fb4e2c2670346631772e` |
| `scripts/w28_digests.sh` | `724624a68ebc8f0c7c585180558aa32ee67aea7ecf0d9f29ccfa4e937f6a621b` |
| `scripts/w28_report.py` | `6d049f3c05acae257398b15461b8c9d637205e0b9ac5aefdb8c210861a04c1ee` |
| `docs/w28-i48-beyond-window-landmark-swa-prereg.md` | `eeead3e1ae29ae0827504ab5660b7994d22320ada62d950cafc019781f2b23eb` |
| `runs/held_out_w28_i48_beyond_window_dilated_swa.json` | `aafebf1670a984dfe0e0cc789cf0c687c5904e3f36dbd1fce7433414fab9f44c` |
| `runs/held_out_w28.log` | `515470434ad4e4bd3f3f972c797831c016c4db2ef4142e1232c117d1804cde73` |
