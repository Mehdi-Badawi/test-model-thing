> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-memory-bridge` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `bf0060e3749ba721f96b8b4b5ded8833f100e6ef`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 1 Medium doc-generalization note, 5 Low clarity/timing notes)

# PR Title: Prototype 3-tier memory hierarchy (working trunk, surprise-gated fast-weight `M`, wake-to-sleep slow consolidation)

## Summary
- Connects TMT's memory components into an end-to-end 3-tier wake-to-sleep pipeline (`python -m tmt.runtime.three_tier_benchmark`, documented in `THREE-TIER-MEMORY.md`):
  - **Tier 1 (Working memory):** recurrent state and embedding trace (`states`, `decaytrace`, `embedids`, `embedrows`).
  - **Tier 2 (Episodic fast-weight `M`):** surprise-gated online wake writes and replay reservoir buffering with slow weights and optimizer state strictly frozen (`model.step(..., fast=False)` without `train_step`).
  - **Tier 3 (Sleep consolidation):** distills wake episodes from fast+slow teacher into slow weights and resets `M = 0` (`clear_fast()` + reservoir drain) upon sleep completion, with full rollback on error.
- Tightens runtime state validation across blocks, model checkpoints, and consolidation tensors (`Block.validate_runtime`, `Model.validate_runtime`, `Consolidation.restore_tensors`) so non-finite runtime arrays (`NaN`, `+Inf`, `-Inf`) are rejected atomically before mutation or disk overwrite.

## Diff Scope vs `experiments`
- 11 files changed (`+1395/-29`) across `THREE-TIER-MEMORY.md`, `src/tmt/`, and `test/`. `LICENSE.md` untouched (MIT). Zero `runs/` artifacts or checkpoints committed.

## Verification
- **Full Pytest Suite:** `115 passed in 28.04s` (independent CPU audit), including `test_nonfinite_runtime_rejected_before_save_load_or_restore` across 6 runtime/consolidation tensor keys and `test_gated_wake_freezes_slow_weights_and_filters_predictable_chatter`.
- **Independent Audit Reproduction (`python -m tmt.runtime.three_tier_benchmark`, `seeds=[11, 22, 33]`, `128` matched slow updates, mean +/- SD):**
  - **Paired `live - reset M` wake accuracy gap (0 slow updates):** **`+64.58 +/- 21.95 pp`** (`77.08 +/- 15.73%` -> `12.50 +/- 6.25%`), proving stored fast-weight `M` directly carries wake recall.
  - **Tier 2 -> Tier 3 sleep transfer gain (`post-sleep M=0` minus `reset M`):** **`+66.67 +/- 15.73 pp`** (`12.50 +/- 6.25%` -> `79.17 +/- 19.09%`, reaching `100%` wake on seed 22).
  - **Honest Negative Chatter/Prior Findings (exit code `1` preserved intentionally):** Raw surprise admitted `100%` of rare noise chatter and `29.86 +/- 7.89%` (`16/48`, `10/48`, `17/48`) of routine chatter (passing selectivity only on seed 22), and wake-only Tier-3 sleep dropped prior retention (`54.17 +/- 36.08%`, seed 22 `12.50%`) below `CE Replay` (`87.50 +/- 12.50%`), motivating follow-up work on learnability gating and prior-balanced sleep.

| Arm | Slow Updates | Prior (%) | Wake (%) | Chatter NLL |
|---|---:|---:|---:|---:|
| Online | 128 | `25.00 +/- 12.50` | `100.00 +/- 0.00` | `0.89 +/- 0.01` |
| Wake-Tier2 (`live M`) | 0 | `22.92 +/- 7.22` | **`77.08 +/- 15.73`** | `2.15 +/- 0.48` |
| Wake-Tier2 (`reset M`) | 0 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.81 +/- 0.73` |
| Full 3-Tier (`M=0` post-sleep) | 128 | `54.17 +/- 36.08` | **`79.17 +/- 19.09`** | `1.32 +/- 0.14` |
| CE Replay | 128 | `87.50 +/- 12.50` | `58.33 +/- 7.22` | `1.26 +/- 0.25` |
| FormatControl | 128 | `100.00 +/- 0.00` | `12.50 +/- 6.25` | `7.27 +/- 0.69` |

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium — Doc generalization before opening upstream)* Generalize the environment-specific reproduction section in `THREE-TIER-MEMORY.md` to portable generic `python -m pytest` / `python -m tmt.runtime.three_tier_benchmark` commands.
2. *(Low notes for completeness)* Explicitly note in `THREE-TIER-MEMORY.md` that wake steps advance recurrent working state (`states`, `decaytrace`, `embedids`, `embedrows`) in addition to `M` and the reservoir (while leaving slow weights and optimizer state frozen), label throughput/`tok/s` columns as hardware-dependent, and retain the transparent disclosure that rare chatter write rate (`100%`) is reported alongside the predefined checks.
