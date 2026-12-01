> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/gated-trace-block` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b2ec8ad8fe1227f7e10992577d1273a02a8fb782`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5` re-audit, **0 Critical / 0 High / 0 Medium**, 3 Low notes)

# PR Title: Add input-gated online trace block (`tmt1`) with exact online eligibility gradients and runtime validation

## Summary
- Adds a new selectable recurrent block `tmt1` alongside existing `tmt0` in `src/tmt/model/blocks.py` (`test/model/test_gated_trace.py`):
  - Computes input-gated online retention & eligibility traces across `O(U * d)` sparse row updates per step (where `U` is unique updated tokens).
  - Enforces strict `validate_runtime` finite checks (`mx.isfinite(...).all()`) across BOTH `tmt0` and `tmt1` runtime state tensors during `Block.restore`, pre-mutation `Model.restore`, and `checkpoint.load` — preserving the existing snapshot untouched when invalid `NaN`, `+Inf`, or `-Inf` values are rejected.
  - Preserves original `tmt0` `ValidationError` message prefixes identically for full backward compatibility.

## Diff Scope vs `experiments`
- 2 files changed (`374 insertions(+), 28 deletions(-)`): `src/tmt/model/blocks.py` (modified) and `test/model/test_gated_trace.py` (added). `LICENSE.md` untouched.

## Verification
- **Full Pytest Suite:** `84 passed in 18.60s` (WSL1) / `84 passed in 25.52s` (independent CPU re-audit).
- **Tightened Gradient Checks (`test/model/test_gated_trace.py`):**
  - Central finite differences (`eps = 0.002` with `math.fsum` accumulation over all gate and embedding coordinates): max abs error **`2.09e-5`** (tolerance `< 5e-5`).
  - Online traces vs unrolled BPTT across every prefix (including repeated tokens and target-only zero-embedding-gradient tokens): max abs error **`1.49e-8`** (`rtol=2e-5, atol=2e-6`).
- **Safety Invariants Verified:** Parametrized `tmt0` and `tmt1` rejection over `NaN`, `+Inf`, and `-Inf` in both `model.restore` and `checkpoint.load` safetensors paths with unchanged model snapshot assertions.

## Honest Mixed Recall Smoke Results & Audit Notes
- **3-Seed Recall Comparison (`dim=32`, `test_gated_trace_three_seed_smoke_comparison`):** Results vs `tmt0` were mixed — `tmt1` outperformed `tmt0` on 2-distractor recall on seed `33` (`62.5%` vs `37.5%`), trailed on seeds `11` and `22`, and tied or trailed on 12-distractor recall (preserved honestly without claiming an empirical recall win).
- **Remaining Low Audit Notes (non-blocking):**
  - `validate_runtime` performs one `mx.eval` + `.item()` sync per field on restore/checkpoint load.
  - `mx.isfinite` runs harmlessly on int32 `embedids` alongside existing range and uniqueness checks.
  - The `O(U * d)` complexity note lives in the code comment (`blocks.py:193`) rather than top-level docs.
