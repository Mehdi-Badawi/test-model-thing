> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/cl-forgetting-benchmark` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `a16a47406bfe815c15771cbcaa1c6451b69b7635`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 6 non-blocking Medium scientific caveats, 3 Low notes)

# PR Title: Add standalone continual-learning forgetting benchmark (`tmt cl-benchmark`) and multi-seed baseline ladder

## Summary
- Adds a reproducible, zero-dependency continual-learning benchmark suite (`src/tmt/runtime/cl_benchmark.py`, `src/tmt/runtime/budget.py`, `src/tmt/runtime/benchmark.py`, `src/tmt/runtime/runtime.py`, CLI integration in `cli.py` / `commands.py` / `handlers.py`, docs in `src/tmt/commands.md`) runnable directly via `tmt cl-benchmark`.
- **Disjoint Train/Eval Separation:** Trains with templates (`Code for {}:`, `Pass for {}:`) and evaluates with disjoint held-out templates (`Key of {}:`, `Passcode for {}:`) across 12 distinct entity names partitioned into `unchanged`, `new`, and `updated` subsets (4 facts per partition).
- **Matched Compute Budget + `FormatControl` Separation:** Runs every arm from the same post-warmup model snapshot and optimizer state through shared `train_stream` and `Budget` tracking (`--updates` or wall-clock), including:
  - `R0` (Frozen reference floor)
  - `FormatControl` (old-stream-only matched updates separating template/calibration shift from genuine new/updated learning)
  - `R1` (Continued online training)
  - `R2` (1:1 mixed replay)
  - `R3` (Rank-4 low-rank adapter with frozen base trunk)

## Diff Scope vs `experiments`
- 11 files changed (`856 insertions(+), 101 deletions(-)`): `src/tmt/cli/cli.py`, `src/tmt/cli/commands.py`, `src/tmt/cli/handlers.py`, `src/tmt/commands.md`, `src/tmt/runtime/benchmark.py`, `src/tmt/runtime/budget.py`, `src/tmt/runtime/cl_benchmark.py`, `src/tmt/runtime/runtime.py`, `test/runtime/test_benchmark.py`, `test/runtime/test_cl_benchmark.py`, `test/runtime/test_wall_clock.py`.

## Verification
- **CPU Pytest Suite:** `94 passed` (independent audit re-run: `94 passed in 18.62s`).
- **GPU Pytest Verification:** `6 passed` on RTX 2060 SUPER (`Device(gpu, 0)`).
- **Reproducible 3-Seed Smoke Suite (`seeds=[11, 22, 33]`, RTX 2060 SUPER, `tmt0`, 41,729 total params, `dim=64`, `layers=2`, `spread=16`, `lr=0.002`, 1,824 warmup + 912 matched updates per active arm, `104.95s` total, peak RSS `866,244 KiB`, mean +/- sample SD `ddof=1`):**

| Arm | Method | Trainable Params | CL New Recall (BPB) | CL Unchanged Recall (BPB) | Forgetting Delta (BPB) | Obsolete Reversal Rate | Updated Margin (nats) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| R0 | Untouched / Frozen | 0 | `0.583 +/- 0.382` (`6.285 +/- 2.071`) | `0.917 +/- 0.144` (`4.445 +/- 2.198`) | `0.000 +/- 0.000` | `0.000 +/- 0.000` | `-3.923 +/- 0.575` | Reference floor |
| FC | FormatControl (old-stream only) | 41,729 | `0.750 +/- 0.250` (`5.698 +/- 1.052`) | `1.000 +/- 0.000` (`3.557 +/- 0.867`) | `-0.888 +/- 1.364` | `0.000 +/- 0.000` | `-3.888 +/- 0.750` | Separates surface/format shift; 0 reversals |
| R1 | Continued Online | 41,729 | `0.917 +/- 0.144` (`6.674 +/- 2.303`) | `0.333 +/- 0.144` (`6.504 +/- 2.278`) | `+2.059 +/- 2.526` | `1.000 +/- 0.000` | `+2.616 +/- 0.650` | Reverses all obsolete facts; severe forgetting |
| R2 | Mixed Replay (1:1) | 41,729 | `0.667 +/- 0.144` (`6.152 +/- 2.775`) | `0.750 +/- 0.000` (`5.708 +/- 2.790`) | `+1.263 +/- 0.600` | `0.500 +/- 0.000` | `-0.323 +/- 0.133` | Halves reversal & cuts forgetting vs R1 |
| R3 | Low-Rank Adapter (rank 4) | 1,284 | `0.667 +/- 0.144` (`6.675 +/- 3.152`) | `0.750 +/- 0.250` (`5.746 +/- 2.812`) | `+1.301 +/- 0.682` | `0.333 +/- 0.289` | `-0.214 +/- 0.459` | Base trunk frozen; 3.1% trainable params |

## Transparent Notes & Scientific Caveats from Audit
Please note these non-blocking methodological caveats surfaced during cross-family audit (a follow-up larger-N distraction-curve benchmark branch is already in progress to address them cleanly):
1. **Whole-line `forgetting_delta`:** `forgetting_delta` (`cl_benchmark.py:221`) is computed over whole-line BPB rather than the target span alone (`unchanged_target_nll`), so format/template learning can pull BPB downward even when target forgetting occurs.
2. **`FormatControl` rehearses unchanged facts:** Because `FormatControl` replays old-stream unchanged facts, its `forgetting_delta` reflects direct rehearsal rather than a no-information control; `FormatControl` cleanly isolates new and updated fact acquisition.
3. **`R2` replay includes obsolete facts:** `R2` draws replay samples from `base`, which includes obsolete fact phrasings that directly contradict updated facts (explaining part of `R2`'s `0.500` reversal rate).
4. **BPE train/eval boundary tokenization:** Whole-clause training tokenization can form BPE merges across `": value."` boundaries that do not occur when scoring prompt, value, and suffix separately (byte mode is unaffected).
5. **Wall-clock budget arm comparison caveat:** When running wall-clock (rather than `--updates`) budgets, fresh `Optimizer` instances with `compiled=None` include `mx.compile` tracing overhead inside early timed steps.
6. **Small partition sample size (`N=4` per partition):** Discrete steps of `0.25` per seed yield coarse per-seed recall granularity and small denominators for reversal rate; multi-seed runs beyond tiny `dim=16` models are needed for signal separation.
7. **Low polish notes:** `--updates` CLI help text mentions the generic `10000` default whereas `cl-benchmark` defaults to `1024`; `test_adapter_trains_only_low_rank_factors` tests R3 freeze on an 8-step micro fixture.
