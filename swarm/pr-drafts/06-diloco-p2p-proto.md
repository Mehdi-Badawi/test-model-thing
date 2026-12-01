> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `feat/diloco-p2p-proto` (local commit pending push/sync to `Mehdi-Badawi/test-model-thing`) -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ead8e60e0cf5df14fb243816db7a6feaa633bb75`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5` re-audit, **0 Critical / 0 High / 0 Medium / 0 Low open**)

# PR Title: Add DiLoCo multi-peer outer optimizer, int8 pseudo-gradient quantization, and Byzantine-robust aggregation

## Summary
- Implements a standalone peer-to-peer / DiLoCo outer optimization module and fault-tolerant aggregation suite (`src/tmt/runtime/diloco.py`, `test/runtime/test_diloco.py`):
  - **Outer Optimizer & Quantized Pseudo-Gradients:** Supports dense and symmetric int8 pseudo-gradient compression (`Int8Tensor` with per-tensor scale, safe float16 clamping to `finfo` range on decode, `outer_lr=0.7` default, optional outer momentum), achieving **~3.98x payload compression** (`570,496` dense vs `143,520` encoded bytes on smoke fixtures, excluding transport headers).
  - **Byzantine-Robust Aggregation & Safety Guards:** Supports `mean`, `trimmed_mean` (reducing trim counts by dropped non-finite peers), and `coordinate_median` (enforcing `N >= 3` and documenting `f < N/2` tolerance).
  - **Non-Finite Drop & Quorum Rollback:** Rejects/drops non-finite (`NaN`/`Inf`) peer losses or pseudo-gradient deltas, restores skipped peers' local state cleanly without corrupting residuals, and rolls back weights and peer local state atomically when accepted quorum drops below threshold.
  - **N=1 Exact Equivalence:** Preserves exact equivalence to single-node training under dense uploads with `outer_lr=1.0`, `momentum=0.0`, and no transform.

## Diff Scope vs `experiments`
- Self-contained in 2 new files: `src/tmt/runtime/diloco.py` and `test/runtime/test_diloco.py` (all existing files untouched).

## Verification
- **Full Pytest Suite:** `106 passed in 4.96s` (clean working tree, all prior re-audit findings verified resolved).
- **3-Seed Smoke Comparison (`seeds=[11, 22, 33]`, 4 peers):**
  - Clean 4-peer BPB: `mean` `0.6571, 0.7330, 0.6777` vs `coordinate_median` `0.6668, 0.7404, 0.6805` (with overall clean `smoke()` mean `0.689` vs median `0.696` — noted transparently).
  - Under **1 corrupt/Byzantine peer**: naive `mean` diverged to `2.2M–15.4M` BPB while `trimmed_mean` / `coordinate_median` stayed bounded at **`0.614–0.727` BPB**.

## Audit Notes
- Re-audit closed all 9 earlier findings with **0 Critical, 0 High, 0 Medium, and 0 Low open issues** (only minor non-blocking docstring/manual `smoke()` notes noted).
