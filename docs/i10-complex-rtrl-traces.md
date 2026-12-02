# Wave 25 — Issue #10: Structured Eligibility Traces, Multi-Timescale Complex Recurrence, and Bounded Associative Memory

**Branch:** `feat/i10-complex-rtrl-traces`  
**Freeze Commit:** `9ef62c80a5fcfcb61499573b83c317e52086e2c0`  
**Constraint:** Strictly online (`0` BPTT, constant `O(1)` sequence state)

## 1. Experimental Design & Matched-Parameter Arms

Five matched-parameter arms (`<= 1.81%` parameter spread across all 5 arms at `dim=32, layers=1`, `vocab=257`) were evaluated on WSL1 CPU:

| Arm | Block | Params | Spread vs `tmt0` | Frozen LR (dev-tuned) |
| :--- | :--- | ---: | ---: | ---: |
| `tmt0` | `TMT0Block` (`spread=4`) | 17,825 | +0.00% | 0.005 |
| `tmt0_multiscale` | `TMT0Block` (`spread=64`) | 17,825 | +0.00% | 0.005 |
| `complex_diag_trace` | `ComplexRTRLBlock` (`trace_mode='diag'`) | 17,921 | +0.54% | 0.005 |
| `complex_rtrl_2x2` | `ComplexRTRLBlock` (`trace_mode='exact_2x2'`) | 17,921 | +0.54% | 0.003 |
| `gdn` | `GatedDeltaNetBlock` (`heads=1, rank=2, spread=64`) | 18,147 | +1.81% | 0.005 |

Dev calibration was performed exclusively on `DEV_SEEDS = (11, 22, 33)` over the interior grid `LR_GRID = (1e-3, 3e-3, 5e-3, 1e-2)`. Held-out evaluation was executed **once** on `HELDOUT_SEEDS = (7601, 7612, 7623, 7634, 7645)` (all `> 7545`, audited unused in git history/refs/worktrees) behind an `O_EXCL` lock (`runs/i10_heldout.lock`) at freeze commit `9ef62c8`.

## 2. Exact Online RTRL Gradient Verification

Measured against exact unrolled BPTT over an 8-step multi-token sequence (`dim=16, layers=1`):

| Arm | Cosine Sim vs BPTT | Relative L2 Error | Max Abs Diff |
| :--- | ---: | ---: | ---: |
| `tmt0` | 1.00000005 | 1.522e-08 | 1.490e-08 |
| `tmt0_multiscale` | 0.99999994 | 1.928e-08 | 2.980e-08 |
| `complex_diag_trace` | 0.91582559 | 4.035e-01 | 4.488e-01 |
| `complex_rtrl_2x2` | 1.00000003 | 5.034e-08 | 5.960e-08 |

`complex_rtrl_2x2` matches exact BPTT to float32 precision (`max_abs_diff = 5.960e-08 < 1e-4`), whereas `complex_diag_trace` exhibits `40.35%` relative L2 error due to omitting the `2x2` pair rotation and phase/decay cross-coupling.

## 3. Held-Out 5-Seed Results (`7601, 7612, 7623, 7634, 7645`)

### 3.1 Multi-Timescale Associative Recall (`4`-choice, chance = `25%`), BPB, CL Shift & Throughput

| Arm | Recall@4 | Recall@16 | Recall@64 | Recall Mean | Next-Byte BPB | CL Unchanged | CL Revised | FormatControl | Throughput (tok/s) | Peak Mem (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tmt0` | 0.3400 | 0.3100 | 0.3000 | 0.3167 | 6.7709 | 0.3875 | 0.3875 | 1.0000 | 1242.9 | 28.1 |
| `tmt0_multiscale` | 0.8800 | 0.7900 | 0.7000 | 0.7900 | 7.6336 | 0.1750 | 0.4875 | 0.4000 | 1112.3 | 29.1 |
| `complex_diag_trace` | 0.7300 | 0.2900 | 0.2800 | 0.4333 | 6.4903 | 0.4000 | 0.4000 | 0.8000 | 273.4 | 37.6 |
| `complex_rtrl_2x2` | **1.0000** | **0.8900** | **0.7500** | **0.8800** | 6.8050 | **0.4125** | 0.3000 | **1.0000** | 157.9 | 41.1 |
| `gdn` | 0.3000 | 0.3000 | 0.2700 | 0.2900 | **6.1943** | 0.1000 | 0.2500 | 0.8000 | 321.0 | 41.2 |

### 3.2 Post-Training Learned Half-Life Quantiles (tokens)

| Arm | Min | Median | Max | Non-Collapsed? |
| :--- | ---: | ---: | ---: | :--- |
| `tmt0` | 0.80 | 1.87 | 9.61 | Short-range (`spread=4`) |
| `tmt0_multiscale` | 0.85 | 8.84 | 172.49 | Yes (expanded upper tail) |
| `complex_diag_trace` | 0.96 | 9.56 | 79.29 | Yes |
| `complex_rtrl_2x2` | 0.97 | 11.24 | 61.88 | Yes (full `[1, 64]` spectrum preserved) |
| `gdn` | 12.91 | 12.91 | 12.91 | Single head (`heads=1`) |

### 3.3 Paired Statistical Comparisons (`complex_rtrl_2x2 - other`, `df=4`, 95% Student-t CI, Holm-Bonferroni)

| Metric | Comparator | Mean Diff | 95% CI | `t` (`df=4`) | `p_raw` | `p_holm` |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `recall_mean` | `tmt0` | +0.5633 | `[+0.4082, +0.7185]` | +10.082 | 0.0005 | **0.0022** |
| `recall_mean` | `tmt0_multiscale` | +0.0900 | `[-0.1777, +0.3577]` | +0.934 | 0.4034 | 0.4034 |
| `recall_mean` | `complex_diag_trace` | +0.4467 | `[+0.2231, +0.6702]` | +5.547 | 0.0052 | **0.0103** |
| `recall_mean` | `gdn` | +0.5900 | `[+0.4134, +0.7666]` | +9.277 | 0.0008 | **0.0023** |
| `recall_16` | `tmt0` | +0.5800 | `[+0.5092, +0.6508]` | +22.749 | 0.0000 | **0.0001** |
| `recall_16` | `tmt0_multiscale` | +0.1000 | `[-0.2041, +0.4041]` | +0.913 | 0.4130 | 0.4130 |
| `recall_16` | `complex_diag_trace` | +0.6000 | `[+0.3403, +0.8597]` | +6.414 | 0.0030 | **0.0091** |
| `recall_16` | `gdn` | +0.5900 | `[+0.2753, +0.9047]` | +5.205 | 0.0065 | **0.0130** |
| `recall_64` | `tmt0` | +0.4500 | `[+0.1071, +0.7929]` | +3.644 | 0.0219 | 0.0541 |
| `recall_64` | `tmt0_multiscale` | +0.0500 | `[-0.3426, +0.4426]` | +0.354 | 0.7415 | 0.7415 |
| `recall_64` | `complex_diag_trace` | +0.4700 | `[+0.1736, +0.7664]` | +4.402 | 0.0117 | **0.0467** |
| `recall_64` | `gdn` | +0.4800 | `[+0.1355, +0.8245]` | +3.868 | 0.0180 | 0.0541 |
| `bpb` | `tmt0` | +0.0341 | `[-0.7984, +0.8665]` | +0.114 | 0.9150 | 0.9150 |
| `bpb` | `tmt0_multiscale` | -0.8286 | `[-1.2409, -0.4163]` | -5.580 | 0.0051 | **0.0202** |
| `bpb` | `complex_diag_trace` | +0.3147 | `[-0.2237, +0.8531]` | +1.623 | 0.1799 | 0.3599 |
| `bpb` | `gdn` | +0.6106 | `[-0.1151, +1.3364]` | +2.336 | 0.0797 | 0.2392 |
| `cl_unchanged` | `tmt0` | +0.0250 | `[-0.7124, +0.7624]` | +0.094 | 0.9295 | 1.0000 |
| `cl_unchanged` | `tmt0_multiscale` | +0.2375 | `[-0.4219, +0.8969]` | +1.000 | 0.3739 | 1.0000 |
| `cl_unchanged` | `complex_diag_trace` | +0.0125 | `[-0.3996, +0.4246]` | +0.084 | 0.9369 | 1.0000 |
| `cl_unchanged` | `gdn` | +0.3125 | `[-0.3902, +1.0152]` | +1.235 | 0.2845 | 1.0000 |
| `cl_revised` | `tmt0` | -0.0875 | `[-0.6296, +0.4546]` | -0.448 | 0.6773 | 1.0000 |
| `cl_revised` | `tmt0_multiscale` | -0.1875 | `[-0.9030, +0.5280]` | -0.728 | 0.5072 | 1.0000 |
| `cl_revised` | `complex_diag_trace` | -0.1000 | `[-0.3097, +0.1097]` | -1.324 | 0.2560 | 1.0000 |
| `cl_revised` | `gdn` | +0.0500 | `[-0.4104, +0.5104]` | +0.302 | 0.7780 | 1.0000 |

## 4. Honest Assessment of Positive, Null, and Negative Tradeoffs

1. **Multi-timescale init (`tmt0_multiscale`) drives most of the recall gain over `tmt0`:** Adding log-spaced `H_i in [1, 64]` alone raises `recall_mean` from `0.3167` to `0.7900`. The additional `+0.0900` recall gain of `complex_rtrl_2x2` (`0.8800`) over `tmt0_multiscale` is **not statistically significant** (`p_holm = 0.4034`), though `complex_rtrl_2x2` significantly improves streaming BPB over `tmt0_multiscale` (`-0.8286`, `p_holm = 0.0202`) and restores `FormatControl` (`1.00` vs `0.40`).
2. **Exact `2x2` RTRL trace is essential for complex recurrence:** `complex_diag_trace` (same forward architecture, diagonal trace only) collapses on medium/long recall (`0.2900` at 16, `0.2800` at 64) and loses significantly to `complex_rtrl_2x2` (`p_holm = 0.0103` on `recall_mean`).
3. **BPB, CL Shift, and Throughput tradeoffs:** `gdn` achieves the lowest streaming BPB (`6.1943` vs `6.8050` for `complex_rtrl_2x2`, `p_holm = 0.2392`, null). All CL Shift (`cl_unchanged`, `cl_revised`) differences are statistically null (`p_holm = 1.0000`). Furthermore, `complex_rtrl_2x2` runs at `157.9 tok/s` (`41.1 MB` peak RSS), which is `~7.9x` slower than `tmt0` (`1242.9 tok/s`) and `~2.0x` slower than `gdn` (`321.0 tok/s`) due to maintaining `2x2` pair input Jacobian traces (`(N, P, 2, 2)`).

## 5. Frozen Artifact Integrity (LF-Normalized SHA-256 Digests)

- `src/tmt/runtime/complex_rtrl_i10.py`: `2490cb66bf3bcf87084af74d7cd51ef8e8bd5d16e69ad47ade2acc0ead0471d3`
- `test/runtime/test_complex_rtrl_i10.py`: `487dcfcdb33c1ab0e19f09b1997b65b2f082508eb3ff61483e4ca34ac588fe58`
- `scripts/run_complex_rtrl_i10.py`: `0047f083269a9a65fe9d0189399639687a7346e5911fb62a23c6aa4f74253dbe`
- Ignored `runs/i10_heldout_results.json` (untracked): `aebf7936e0d8448a729c4bb245357b72ab0ec01ffd0060a5db68c92ac2470001`
- Ignored `runs/i10_heldout.lock` (untracked): `0d9c10229ff2820a454bddba17e818769700475adfea5649fd9b6b567a4dd9a9`
