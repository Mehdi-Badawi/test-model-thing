> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/gdn-cms-block` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `62e0a46107b8bcadef1b71fd180e1927d38dae5e`
> - **Cross-Family Audit Verdict:** **APPROVE** (`codex/gpt-6.2-sol`, 0 Critical / 0 High / 0 Medium / 0 Low)

# PR Title: Add Gated DeltaNet (`gdn`) and Continuum Memory System (`cms`) recurrent blocks with atomic runtime validation

## Summary
- Adds `gdn` (Gated DeltaNet) and `cms` (Continuum Memory System) recurrent blocks (`src/tmt/model/modern_blocks.py`) registered cleanly alongside `tmt0` without circular imports (`Block.restore` in `src/tmt/model/blocks.py` validates finite runtime fields atomically before mutating state).
- Resolves all numerical stability and checkpoint safety checks:
  - `_unit` clamps squared norms before `sqrt`, ensuring finite backward gradients even on zero keys and queries at `dim=1` and `dim=4`.
  - Decay traces match autodiff across variable decay logits (`max abs err 5.96e-8` over 6 steps), and half-life decay logits clamp cleanly within `±12` at extreme `spread=1e8` while keeping finite nonzero gradients.
  - `Block.restore`, `Model.restore`, and `checkpoint.load` all atomically reject `NaN`, `+Inf`, and `-Inf` in any runtime field (`memory`/`states`, `readout`, `decaytrace`), leaving prior layer/model tensors and checkpoint files untouched.

## Diff Scope vs `experiments`
- 3 files changed (`src/tmt/model/blocks.py`, `src/tmt/model/modern_blocks.py`, `test/model/test_modern_blocks.py`). `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `107 passed in 2.44s` (independent CPU re-audit).
- **Independent Atomic Restore & Checkpoint Probes:**
  - Direct `Block.restore`, `Model.restore`, and `checkpoint.load` rejected `18/18` poisoned cases (`NaN`, `+Inf`, `-Inf` across all 3 runtime fields for both `gdn` and `cms`), leaving prior runtime tensors and lower layers exact/unchanged.
  - Valid restores, checkpoint round-trips, resumed training, and `tmt0` backward compatibility all passed.
