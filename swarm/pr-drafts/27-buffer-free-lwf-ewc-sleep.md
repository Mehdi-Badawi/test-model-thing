> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/buffer-free-lwf-ewc-sleep` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/sleep-consolidation-v2` `02bc35c`)*
> - **Commit SHA:** `ff012d97c732a81ffa98c15f498a167523ddb849`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 2 Medium / 4 Low)

# PR Title: Add Decoupled EWC and Buffer-Free LwF-Anchored Sleep baselines on scoped overlap

## Summary
- Implements Decoupled EWC (post-update Fisher pull bypassing AdamW moment normalization, safely clipped and finite-validated with `max |pull - analytic| = 2.38e-7` and optimizer state identical to plain AdamW) alongside Coupled AdamW-EWC and SGD-EWC.
- Adds Buffer-Free LwF-Anchored Sleep (`0` stored prior episodes, `26,420 B` frozen anchor, exact `64` slow updates per arm, zero held-out wrapper leakage).

## Diff Scope vs `experiments`
- 8 files changed (`README.md`, `model.py`, `consolidation.py`, `validation.py`, 2 new source modules, 2 test modules). `LICENSE.md` untouched (MIT). Zero PII, local paths, or runtime artifacts committed.

## Verification
- **Full Pytest Suite:** `115 passed in 32.28s` (independent CPU audit).
- **5-Seed (`11, 22, 33, 44, 55`) Head-to-Head on `scoped_overlap` (`λ=50,000`, `64` slow updates/arm, independently reproduced across all 5 seeds):**
  - `Plain LwF` (`0 B` prior buffer, `26,420 B` anchor): `70.00%` prior / `65.00%` new.
  - `Buffer-Free LwF-Sleep` (`0 B` prior buffer, `26,420 B` anchor): `50.00%` prior / `80.00%` new.
  - `Sleep Uniform KL (100%)` (`67,328 B` prior buffer, `0 B` anchor): `72.50%` prior / `66.25%` new (`79.2% / 62.5%` on the 3-seed subset).
  - `Coupled AdamW-EWC`: `52.50%` prior / `92.50%` new; `Decoupled EWC`: `45.00%` prior / `100.00%` new (up from `16.25% / 100.00%` at `λ=0`); `SGD-EWC`: `85.00%` prior / `53.75%` new (`66.25% / 57.50%` at `λ=0`).
  - `CE Replay (100%)`: `61.25% / 63.75%`; `Online`: `16.25% / 100.00%`; `FormatControl`: `100.00% / 28.75%`.

## Transparent Scientific Caveats (Medium M1–M2)
- `λ=50,000` sits at the upper edge of the λ grid chosen from prior-stream Fisher scaling on the same 5 seeds; extend `λ` past `5e4` or note that coupled/decoupled rankings remain trade-offs at that grid boundary.
- Frame 5-seed comparisons honestly as retention-plasticity trade-offs (80 binary outcomes per mean, asymmetric anchor weights `1.0` for buffer-free vs `0.25` for replay disclosed).
