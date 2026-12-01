> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-16night-power` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/selective-lwf-16night-horizon` `563047b`)*
> - **Commit SHA:** `467a7a3f2d40566990f287c3f499baa19ad32582` *(strict docs-only diff in `docs/selective-lwf-16night-power.md` over freeze `fa48a20bde7616e69dc74621ba1ca65913611a7f`; zero `src/` or `test/` edits; noreply identity `313264730+Mehdi-Badawi@users.noreply.github.com` on `fa63545` & `467a7a3`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `1` Low non-blocking wording nit** at line 88 noting Wave 16 − Full Sleep KL vs Wave 14 Hybrid − Full Sleep fresh twice-revised `[-18.19, 85.69]`; all `5/5` prior findings `M1–M2` & `L1–L3` closed; all `10/10` artifact SHA-256 digests re-hashed and matched; **`199 passed, 0 failed, 0 skipped in 749.01s (0:12:29)`** VPS CPU on loaded host; remediation author run `1237.04s`; initial audit `704.63s`; original `1497.71s`)

# PR Title: Pin Seed-88 CPU determinism and evaluate 10-seed 16-night Selective LwF power separation (`docs/selective-lwf-16night-power.md`)

## Summary & Pooled 10-Seed `(44..88, 99, 111, 122, 133, 144)` Results
- **Execution-Stack Determinism Fix & Accounting Cleanup:** Pins explicit `mx.stream(mx.cpu)` across cross-process CPU execution (with deterministic CPU regression coverage explaining Wave 16's Seed-88 `30/32 -> 32/32` shift) and deduplicates `EPISODE_BYTES` (`<= 1,172 B` retained vs `67,328 B` for `Full Sleep Uniform KL` at matched `64` slow updates across `1,280` arm-nights).
- **Pooled `10`-Seed N16 Separation Over `Online` (see Fresh-5 Cohort Qualification under `M1`):**
  - **Revision overall:** **`94.87%`** vs `Online 84.51%` (**`+10.36 [2.09, 18.62]`** pp).
  - **Combined overall:** **`96.77%`** vs `Online 91.69%` (**`+5.08 [1.30, 8.87]`** pp).
  - **Twice-revised latest:** **`154/160 (96.25%)`** vs `Online 116/160 (72.50%)` (`+23.75 [-1.08, 48.58]` pp).
  - **Versus `Full Sleep Uniform KL`:** `+31.25 pp` (Revision) and `+31.83 pp` (Combined), with all four Wave 16 − Full Sleep KL paired Student-t intervals above zero in both cohorts.

## Verified Audit Closures (`M1–M2`, `L1–L3`) & Confirmatory Follow-Up
1. **`M1` (Fresh-5 vs Pooled 10-Seed Distinction):** Explicitly discloses at line 5 that on the `5` truly fresh unseen seeds `(99, 111, 122, 133, 144)` alone (`94.55%` rev, `96.88%` comb, `97.50%` twice-revised), EVERY Wave 16 − Online 95% Student-t CI spans zero (`[-0.09, 0.88]`, `[-8.68, 28.86]`, `[-3.86, 13.69]`, and `[-6.99, 44.49]`), clearly separating those `5` fresh seeds from the pooled 10-seed second-look cohort (`+10.36 [2.09, 18.62]` and `+5.08 [1.30, 8.87]`). *(Note: Zero-reuse 10-fresh-seed separation on `(155..254)` was subsequently tested and confirmed in stacked branch `feat/selective-lwf-16night-fresh10` @ `a621afc`.)*
2. **`M2` (Dev Selection Tie-Break):** Explicitly discloses the exact dev rank tie (`-0.08343597799477115` between `replay12-strong` and `replay16-plastic`, confirmed equal in `selection.json`) broken by grid order, and states that no dev candidate achieved a positive twice-revised lower bound (best `-8.34 pp`).
3. **`L1` (Statistical Convention):** Clarifies intervals are unclipped and pointwise, with no multiplicity adjustment.
4. **`L2` (Artifact Checksums):** Lists all `10` SHA-256 digests and explains why the three probe files are identical; all `10/10` were independently re-hashed and matched by the final re-audit.
5. **`L3` & Provenance:** Cites initial completed Claude Sonnet 5.5 audit `VPS-AUDIT-CLAUDE-16NIGHT-LWF-POWER` (`APPROVED WITH RESERVATIONS`, `199 passed in 704.63s`). Non-blocking Low nit: naming Wave 16 explicitly in line 88 clarifies Wave 14 Hybrid − Full Sleep KL (`[-18.19, 85.69]` fresh twice-revised).

## Diff Scope & Verification
- **Post-Freeze Diff (`fa48a20..467a7a3`):** Touches ONLY `docs/selective-lwf-16night-power.md` (138 insertions; zero `src/` or `test/` changes vs freeze `fa48a20`).
- **Full Pytest Suite:** `199 passed, 0 failed, 0 skipped in 749.01s (0:12:29)` on VPS CPU (`VPS-REAUDIT-CLAUDE-16NIGHT-LWF-POWER`; remediation author run `1237.04s`; initial audit `704.63s`; original `1497.71s`).
- **Hygiene:** Zero tracked `runs/` files, zero `/home`/`/Users`/`C:\`/email/`.t3` PII leaks, and GitHub noreply identity (`313264730+Mehdi-Badawi@users.noreply.github.com`) verified on `fa63545` and `467a7a3`.
