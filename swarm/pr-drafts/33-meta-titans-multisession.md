> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/meta-titans-multisession` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/meta-titans-3tier-sleep` `a21212e`)*
> - **Commit SHA:** `9ed8bc6aa7405708db8b301caf9a4527a0956a28`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 1 Medium cross-platform float note / 4 Low)

# PR Title: Add 4-night multi-session Meta-Titans Tier-2 to Tier-3 sleep consolidation with resumable checkpoints

## Summary
- Extends clipped Meta-Titans Tier-2 `M` -> Tier-3 Sleep consolidation (`a21212e`) across 4 sequential nights (`N1..N4`, disjoint and shared `S3`-revision curricula, `seeds=[11, 22, 33]`, exact `64` slow updates per trained night, `0` for `wake_reset`), enforcing `fast=False`, fresh zero input state, and `M=0` on all morning probes.
- Adds resumable multi-night CLI execution (`--through-night`, `--resume`) and evaluates `Wake-only (M=0)`, `Online`, `CE Replay`, `Unrestricted Sleep KL`, `Sleep KL + Prior Anchor`, `Scoped Entity-Embedding Sleep KL`, and `FormatControl`.

## Diff Scope vs `experiments`
- Stacked on `a21212e`, modifying `8` files (`+667` lines) including `docs/titans-multisession-results.md` and multi-session runtime/tests. `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `119 passed in 111.72s` (independent CPU audit).
- **Independent Audit Invariants:**
  - Verified exact `64` slow updates/night (`128` sleep calls / `4,096` query rows per trained arm/curriculum/night; `0` for `wake_reset`) and `112/112` isolated morning probes with `fast=False` and `M == 0`.
  - Verified zero held-out wrapper leakage across `9,216` full-budget pretraining episodes/seed and across all sleep/wake/anchor streams.
  - Verified Night-2 and Night-4 CLI `--resume` byte-identical output (`sha256` match, `714/714` tensors across `14` checkpoints, `0` nonzero `M`, zero redundant pretraining on resume).
- **Multi-Session (`N4`, `M=0` morning probes, Disjoint / Shared):**
  - `Scoped Entity-Embedding Sleep KL`: **`87.50% / 82.74%`** with **exact `0.0` untouched prior logit drift** across nights `2–4` for all 3 seeds, and **`58.33 ± 7.22%`** `S3` revised-value accuracy (`+45.83 pp` over pre-sleep `12.50 ± 21.65%`, vs `CE Replay` `36.46 ± 16.04%`).
  - `CE Replay`: **`96.74% / 88.54%`** (overall latest-value leader).
  - `Online`: `76.69% / 58.78%`; `Sleep KL + Prior Anchor`: `61.98% / 57.44%`; `Unrestricted Sleep KL`: `53.78% / 50.45%`; `FormatControl`: `43.62% / 31.55%`; `Wake-only (M=0)`: `22.40% / 24.40%`.

## Audit Disclosures
1. **Oracle entity scope (`L1`):** `sleep_kl_scoped` limits sleep updates to embedding rows corresponding to current-session entity IDs (`current.facts` keys), whereas `CE Replay` operates without scope privilege; label-free self-localized sleep is pursued as a follow-up.
2. **Cross-platform float sensitivity (`M1`):** `275/308` table cells in `docs/titans-multisession-results.md` reproduce identically on an independent CPU host; `33` `Sleep KL + Prior Anchor` and `Online` `N3–N4` cells vary `1–8 pp` across CPU platforms, while `Scoped Entity-Embedding Sleep KL`, `CE Replay`, and all headline claims match exactly.
3. **Sample size & control framing (`L2–L3`):** Evaluations cover `n=3` seeds with wide spreads; `FormatControl` intentionally trains on `S1` labels on `N2–N4`.
