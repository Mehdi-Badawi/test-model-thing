> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-wake-to-sleep-transfer` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `ac86e618bd1f5053d9a14a00b107a0779f167b14` *(strict docs-only diff in `docs/titans-wake-to-sleep-transfer.md` over code/test freeze `18c2efcaa3e32f73a2e8b9d1ccb46709ab760837`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across the commit range)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` non-blocking Low**, **`205 passed, 0 failed, 0 skipped in 195.83s (0:03:15)`** Host R WSL1 CPU; author run `177.74s` / `216.11s`; both artifact SHA-256 digests verified on sibling disk [`dev.json` `b37d6cc283becb01063945cec9d11bff68e7d9a68b50fac8c6017534a2c5f9a0`, `held-out.json` `246a0ee8186b6392ec9c40c49975db9923248fc1c18d1a857a5574abcc2077c1`] and Student-t `df=7` CIs independently recomputed)

# PR Title: Narrow Wake-to-Sleep morning consolidation gap with calibrated pooled replay targets (`docs/titans-wake-to-sleep-transfer.md`)

## Summary & Held-Out (`8` Fresh Seeds `667..744`, `755.57s`) Results
- **Pre-Freeze Dev Calibration (`11, 22, 33`, `379.63s`):** Selected `harder_pool` (temperature `0.10`, `99%` answer-set mass before masking, pooled replay targets; dev mean morning latest **`96.343%`** vs `96.111%` sharp mass/pool and `95.046%` mass/pool mass). Frozen module pins `SELECTED='harder_pool'` and `dev_sha256`, and held-out execution enforces `PRIOR_SEED_MAX` rejection of any seed `<= 599` plus exact ordered seed list prior to checking the freeze SHA or running training (verified by unit tests on `11`, `88`, and `599`).
- **Narrowed Wake-to-Morning Consolidation Gap:** On `8` fresh held-out seeds (`667..744`), `harder_pool` reached **`98.75%`** (`4N`) and **`98.78%`** (`8N`) morning latest recall (vs Wave 16 `96.25%` and `95.31%`), cutting the Wake-to-morning gap by **`6.64 pp [0.05, 13.23]`** at `4N` and **`3.91 pp`** at `8N`, with **`100.00%`** (`4N` revised = **`+15.63 pp [+0.07, +31.18]`** vs Wave 16; exact `15.625`) Night-4 revised recall.
- **Night-1 Target Calibration Diagnostics:** Dev / held-out Night-1 answer-set mass **`24.16%`**, conditional confidence **`48.27%`**, and observed-answer probability rising **`9.93% -> 91.90%`** (dev) and **`7.66% -> 94.32%`** (held-out).
- **Exact Zero Untouched-Prior Drift:** Verified exact **`0.0`** prior logit drift across all **`224/224`** held-out and **`168/168`** dev checks (`7,368,704` logit comparisons = `7,168` untouched facts x `1,028` logits).

## Honest Caveats & Independent Audit Verification (`0` Crit / `0` High / `0` Med / `2` Non-Blocking Low)
- **Disclosed Limitations (Already Documented):**
  - Paired latest-recall intervals vs Wave 16 span zero (**`+2.50 pp [-0.46, +5.46]`** at `4N` and **`+3.47 pp [-0.40, +7.35]`** at `8N`).
  - Calibrated `harder_pool` still trails matched scoped `Online` (`100.00%` at `4N` and `99.83%` at `8N`; paired **`-1.25 pp [-2.37, -0.13]`** and **`-1.04 pp [-2.07, -0.01]`**).
  - `T = 0.10` was evaluated only with pooling, and Wake vs morning evaluations use separate wrapper sets.
- **Independent Audit (`R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER`):** Independently recomputed `df=7` Student-t latest-accuracy CIs and verified both `runs/wave22/` SHA-256 digests on the sibling worktree disk (`dev.json` `b37d6cc283becb01063945cec9d11bff68e7d9a68b50fac8c6017534a2c5f9a0`, `held-out.json` `246a0ee8186b6392ec9c40c49975db9923248fc1c18d1a857a5574abcc2077c1`).
- **`2` Non-Blocking Low Notes:**
  1. `4N` revised lower bound `+0.07 pp` is marginal and unadjusted (doc already states `"Intervals are marginal"`; adding a `"post hoc, not corrected"` note is optional).
  2. `4N` Wake-to-morning gap reduction (`6.64 pp [0.05, 13.23]`) is borderline and was not separately recomputed from raw artifacts in the audit (Wake/morning wrapper separation is disclosed).

## Diff Scope & Verification
- **Post-Freeze Diff (`18c2efc..ac86e61`):** Touches ONLY `docs/titans-wake-to-sleep-transfer.md` (`git diff 18c2efcaa3e32f73a2e8b9d1ccb46709ab760837..HEAD -- src/ test/` is `0` bytes).
- **Full Pytest Suite (Host R WSL1 CPU):** **`205 passed, 0 failed, 0 skipped in 195.83s (0:03:15)`** (`R-AUDIT-CLAUDE-TITANS-WAKE-TO-SLEEP-TRANSFER`; author run `177.74s` / `216.11s`).
- **Hygiene:** `HEAD` `ac86e618bd1f5053d9a14a00b107a0779f167b14` matches `origin/feat/titans-wake-to-sleep-transfer`, clean working tree, zero tracked `runs/` files, zero PII/local paths, and GitHub noreply identity verified on all range commits.
