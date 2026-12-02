> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/self-localized-recurrent-titans` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `c23a00e291c62b7a70e410c25f17d033ada0f368` *(strict docs-only diff in `docs/self-localized-recurrent-titans.md` over code/test freeze `f15ce92fa4513542dcdc456de4f0424eb13fc2d3`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across all `19` commits in `experiments..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`159 passed, 0 failed, 0 skipped in 189.13s (0:03:09)`** VPS CPU; docs remediation `289.65s`; initial audit `167.27s`; all `8` SHA-256 digests verified on disk incl. router parameter hash `6605f1b4...707a`; initial `M1` & `3` Low findings cleanly closed)

# PR Title: Break one-hot DF localization tie using self-localized softsign recurrent Titans wake salience (`docs/self-localized-recurrent-titans.md`)

## Summary & Held-Out (`5` Fresh Seeds `638, 649, 660, 671, 682`, `84.77s`) VPS CPU Results
- **Breaking the Wave 20 One-Hot DF Tie:** Softsign router (`calibration NLL = 0.267792`) preserved order-sensitive operator reversal while cleanly separating parameter writes and untouched-prior drift across both Disjoint and Shared evaluation regimes:
  - Unlocalized `DF` produced nonzero first-step gradients and modified all `48` permitted rows (`32` wrappers; `33.33%` precision / `100%` recall / `50.00%` F1, **`0.864`** peak prior drift).
  - **`Wake Salience`** modified every current-key row and **`0`** wrappers (**`100% / 100%`** N4 Disjoint/Shared recall, **`100% / 100% / 100%`** P/R/F1, **`0.000`** peak prior drift).
- **Verified Paired Student-t Intervals (Matching `heldout.json`):**
  - **Primary DF vs Salience Peak-Drift Difference:** **`-0.8642 logits [-1.2268, -0.5016]`** (`-0.86416 [-1.22676, -0.50157]`).
  - **N4 NLL:** **`-1.472e-5 [-2.206e-5, -7.378e-6]`** (Disjoint) and **`-1.928e-5 [-3.419e-5, -4.375e-6]`** (Shared).
  - **Localization Differences:** **`+66.67 / 0.00 / +50.00`**.
  - **Salience vs `Fixed top-16` (`94.96% / 94.38%`, `85.32%` F1, `0.327` drift):** **`+5.045 pp [4.377, 5.712]`** (Disjoint) and **`+5.625 pp [4.600, 6.650]`** (Shared).

## Docs Remediation & Final Re-Audit Closure (`0` Crit / `0` High / `0` Med / `0` Low)
- **`M1` Closed:** Seed-11 hard-argmax numbers are explicitly labeled as an **unarchived dev diagnostic** (no persisted digest), while soft-routing numbers trace cleanly to `dev-frozen.json` (`seed 11`, Disjoint `df_threshold` arm: `32` wrappers nonzero grad/changed on `16`-fact N1, `0.766514` [`0.7665138`] drift on `12`-fact N2, `0` peak drift across all `3` cutoffs).
- **All `3` Low Notes & Provenance Documented:** Recorded tied `peak_drift <= 15` dev rank gate, fixed-cohort unadjusted `n=5` Student-t CI scope, multi-worktree workspace external seed scan note, and initial Claude audit provenance (`APPROVED WITH RESERVATIONS`, `159 passed in 167.27s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`f15ce92..c23a00e`):** Touches ONLY `docs/self-localized-recurrent-titans.md` (`git diff f15ce92fa4513542dcdc456de4f0424eb13fc2d3..HEAD -- src/ test/` is `0` bytes; `b22e23c..HEAD` prose-only `8` insertions / `2` deletions leaving every table, metric, and digest intact).
- **Artifact Integrity:** All `8` recorded SHA-256 digests verified on disk (`dev-frozen.json`, `heldout.json`, `heldout.log`, `heldout.json.started`, `artifact-audit.json`, `dev-frozen.log`, `frozen-pytest.log`, plus shared router `parameter_sha256` `6605f1b4...707a` in `dev-frozen.json` and `heldout.json`).
- **Full Pytest Suite (VPS CPU):** **`159 passed, 0 failed, 0 skipped in 189.13s (0:03:09)`** (`VPS-REAUDIT-CLAUDE-RECURRENT-TITANS-SELF-LOCALIZE`; remediation `289.65s`; initial audit `167.27s`).
- **Hygiene:** Clean working tree at `c23a00e291c62b7a70e410c25f17d033ada0f368`, zero tracked `runs/`, zero PII or local paths, and GitHub noreply identity verified on all `19` commits in `experiments..HEAD`.
