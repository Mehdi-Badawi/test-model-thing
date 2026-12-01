> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-heldout-validation` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/three-tier-learnability-gate` `1f253ad`)*
> - **Commit SHA:** `091ac2981ebb3a84fcba1b77b7c68fb67de975cb`
> - **Cross-Family Audit Verdict:** **APPROVE** (`antigravity/gemini-4-hydrogen`, 0 Critical / 0 High / 0 Medium / 1 Low)

# PR Title: Add frozen dev/test validation and two-stage gating recovery for 3-tier memory

## Summary
- Adds `src/tmt/runtime/three_tier_validation.py` freezing configuration selection (`f5a3b1b`) on development seeds `(11, 22, 33)` prior to evaluating untouched held-out seeds `(44, 55, 66, 77, 88)`, keeping adaptation strictly label-free (`wake_step` never inspects oracle partition tags).
- Evaluates `Learnability Gain (80/48)`, `Recurrence+Surprise (80/48)`, and `Two-Stage Recovery (94/34)` under matched `128` slow updates, and scrubs `THREE-TIER-MEMORY.md` to portable generic commands (`0` local/host matches).

## Diff Scope vs `experiments`
- Stacked on `1f253ad`, modifying `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/three_tier_benchmark.py`, `THREE-TIER-MEMORY.md`, and adding `src/tmt/runtime/three_tier_validation.py` + `test/runtime/test_three_tier_memory.py` unit tests. `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `135 passed in 44.28s` (independent CPU audit).
- **Independent 5-Seed Held-Out (`44, 55, 66, 77, 88`) Reproduction (`python -m tmt.runtime.three_tier_validation test --json`):**
  - `3-Tier Learnability Gain (80/48)`: `71.25 ± 10.46%` post-sleep `M=0` wake / `80.00 ± 11.18%` prior / `44.38% (71/160)` fact writes / **`0/80`** rare chatter / `92.22%` precision.
  - `3-Tier Recurrence+Surprise (80/48)`: `68.75 ± 20.25%` wake / `76.25 ± 9.27%` prior / `31.25% (50/160)` fact writes / **`0/80`** rare chatter / `94.55%` precision.
  - `3-Tier Two-Stage Recovery (94/34)`: `61.25 ± 9.27%` wake (`-8.75 pp` below 70% target, honestly disclosed in `THREE-TIER-MEMORY.md`) / `85.00 ± 10.46%` prior / **`76.25% (122/160)`** fact writes / **`0/80`** rare chatter / `98.46%` precision.
  - `Online (0/128)`: `97.50% / 47.50%`; `CE Replay (64/64)`: `67.50% / 82.50%`; `FormatControl (128/0)`: `22.50% / 100.00%`.
