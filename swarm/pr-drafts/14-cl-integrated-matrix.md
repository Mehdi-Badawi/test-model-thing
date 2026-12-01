> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/cl-integrated-matrix` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `fb04d6b2b09b6415c87add0a0a5808f3a66d5b57`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 3 Medium interpretation/fairness caveats, 6 Low notes)

# PR Title: Integrate batched training, `tmt1` gated trace, wake-to-sleep consolidation, and CL benchmark into unified 9-arm matrix

## Summary
- Unifies four audited capabilities — `batched-training`, `gated-trace-block` (`tmt1`), `sleep-consolidation`, and `cl-forgetting-benchmark` — onto a clean shared contract (`_DiagonalTraceBlock` shared cleanly between `tmt0` and `tmt1`, namespace-isolated `c.*` consolidation checkpoint tensors, and consistent `Model` / `Optimizer` / `TrainingRun` APIs).
- Adds reproducible unified runner `python -m tmt.runtime.cl_matrix` comparing 9 continual-learning arms across both `tmt0` and `tmt1`.

## Diff Scope vs `experiments`
- 23 files changed (`+3003/-194`). `LICENSE.md` untouched.

## Verification
- **Full Pytest Suite:** `146 passed in 79.80s` (independent CPU audit; `51.64s` on initial run).
- **Independent Audit Parity Probes Verified (`tmt0` & `tmt1`):**
  - `(1, 1)` `train_window` vs `train_step`: bit-equal parameters after 6 updates.
  - `(1, 3)` window vs 3 scalar steps at `lr=0`: max abs diff `1.5e-8` (`tmt0`) and `3.0e-8` (`tmt1`).
  - Batch lane isolation (`B=2, T=3` with diverging lane 1): `0.0` max abs diff on lane 0 states and traces.
- **9-Arm 3-Seed Matrix (`seeds=[11, 22, 33]`, `dim=64`, `layers=2`, `spread=16`, `(B, T)=(1, 1)`, 1,824 warmup + 912 matched optimizer updates per active arm, `tmt0` loss, mean +/- sample SD):**

| Arm | New recall | Unchanged recall | Forgetting Δ BPB | Obsolete reversal | Updated margin (nats) | FormatControl Δ BPB | Trainable params | Wall-clock (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | `0.583 +/- 0.382` | `0.917 +/- 0.144` | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | `0.888 +/- 1.364` | 0 | `0.000 +/- 0.000` |
| FormatControl | `0.750 +/- 0.250` | `1.000 +/- 0.000` | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | `0.000 +/- 0.000` | 41,729 | `2.732 +/- 0.016` |
| R1-tmt0 | `0.917 +/- 0.144` | `0.333 +/- 0.144` | `2.059 +/- 2.526` | `1.000 +/- 0.000` | `2.616 +/- 0.650` | `2.947 +/- 2.308` | 41,729 | `2.724 +/- 0.008` |
| R2-replay-tmt0 | `0.667 +/- 0.144` | `0.750 +/- 0.000` | `1.263 +/- 0.600` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | `2.151 +/- 1.963` | 41,729 | `2.702 +/- 0.003` |
| R3-lora-tmt0 | `0.667 +/- 0.144` | `0.750 +/- 0.250` | `1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | `2.189 +/- 1.951` | 1,284 | `1.392 +/- 0.014` |
| R1-tmt1 | `0.917 +/- 0.144` | `0.417 +/- 0.144` | `2.439 +/- 2.841` | `1.000 +/- 0.000` | `2.458 +/- 0.822` | `2.893 +/- 2.302` | 42,113 | `3.679 +/- 0.012` |
| R2-replay-tmt1 | `0.667 +/- 0.144` | **`0.833 +/- 0.144`** | `1.594 +/- 0.747` | `0.444 +/- 0.096` | `-0.269 +/- 0.187` | `2.049 +/- 1.813` | 42,113 | `3.671 +/- 0.045` |
| Sleep-tmt0 | `0.583 +/- 0.144` | `0.667 +/- 0.289` | **`-0.782 +/- 1.253`** | `0.417 +/- 0.144` | `-0.702 +/- 0.933` | `-1.107 +/- 1.421` | 41,729 | `9.109 +/- 0.195` |
| Sleep-tmt1 | `0.500 +/- 0.000` | `0.667 +/- 0.382` | `-0.457 +/- 0.937` | `0.361 +/- 0.127` | `-0.680 +/- 0.915` | `-0.928 +/- 0.844` | 42,113 | `12.347 +/- 0.049` |

*(Audit rerun matched all cells except last-digit SD/mean rounding `0.599 -> 0.600` on R2-tmt0 forgetting SD and `-0.927 -> -0.928` on Sleep-tmt1 FormatControl Δ, reflected above.)*

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium — Parameter Match)* `tmt1` has `+384` parameters (`+0.92%`, gate projections) compared to `tmt0`.
2. *(Medium — Sleep Budget & Control Differences)* Sleep arms additionally perform wake arrivals (adapting a temporary `16,448`-param fast decoder), use `teacher + anchor` KL + context-truncated replay, and define `FormatControl` via prior-reservoir replay rather than old-stream substitution, so online vs Sleep columns should not be interpreted as equal-FLOP controls.
3. *(Medium — Statistical Power)* With `n=3` seeds and `4` facts per partition, recall varies in `0.25` steps and several SDs exceed their means; results are descriptive baselines rather than significance claims.
4. *(Low polish before opening upstream)* Clean host-specific CLI hints from `swarm/WAVE3-MATRIX.md` (or omit `swarm/` doc from PR if preferred), optionally register `cl-matrix` as a CLI subcommand, and note that wall-clock seconds depend on host hardware/load.
