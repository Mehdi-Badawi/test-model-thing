> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-hard-unsaturated` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/three-tier-unified-cl` `8fe3d20c`)*
> - **Commit SHA:** `3fbfb4f19f7e68075b994ea62829956745e7f4ac` *(strict docs-only diff in `docs/three-tier-hard-unsaturated.md` over code/test freeze `279903ffa78fd94b40686afc76a20dd3047468a1`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across commits `279903f~3..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `2` optional doc-wording Low**, **`206 passed, 0 failed, 0 skipped in 163.14s (0:02:43)`** VPS CPU; author run `356.56s`; independent stdlib-only recomputation of all `48` paired Holm cells [`8` primary, `40` exploratory], `dev.json` source hashes, `held-out.json` / `held-out-raw.json` / `.started` receipt matching, and all `6` SHA-256 digests on disk)

# PR Title: Evaluate non-saturated 8/16-night 3-tier unified CL with OOD chatter & active Titans separation (`docs/three-tier-hard-unsaturated.md`)

## Summary & Held-Out (`8` Seeds, Single `310.08s` Invocation) VPS CPU Results
- **Non-Saturated Stress Range Achieved:** Under increased nightly fact load, double-revision conflict pressure, and `8`- / `16`-night horizons, both `Online` and `Wake-Only` dev (`11, 22, 33`) baselines landed in the target `40–75%` mean band at both endpoints (`3` individual dev seed-endpoint exceptions disclosed: `Wake-Only 8N latest seed 22 = 78.95%`, `Online 8N revised seed 33 = 35.0%`, `Online 16N revised seed 11 = 35.0%`). On held-out, `Online 8N revised` fell below the band at **`33.75%`**, while all other `Online` and `Wake-Only` held-out means stayed in band.
- **Primary Titans Teacher-Path Breakthrough:** `Mask-Only` minus `No-Titans Selective LwF` significantly improved revised-fact recall at both horizons across all `8` held-out seeds:
  - **8 Nights (`8N`):** **`+18.125 pp [8.93, 27.32]`** (Holm `p = .0139`)
  - **16 Nights (`16N`):** **`+21.25 pp [9.27, 33.23]`** (Holm `p = .0203`)
- **Honest Unresolved Active Erasure (`beta = 0.5`):** Dev selection picked `beta = 0.5` (`+1.67 pp` dev gain from `+10` on 1 of 6 seed-endpoints). On held-out, `beta = 0.5` triggered **`462.125`** times/seed at `8N` (`331.75` on facts) and **`457.25`** times/seed at `16N` (`327.0` on facts), yet `Full (beta = 0.5)` minus `Mask-Only` revised accuracy remained statistically unresolved on both primary metrics:
  - **8 Nights (`8N`):** **`+2.50 pp [-1.37, 6.37]`** (Holm `p = .341`)
  - **16 Nights (`16N`):** **`-0.625 pp [-3.30, 2.05]`** (Holm `p = .598`)
- **Disjoint-Wrapper Wake Gate (`2.0` nats):** Selected gate threshold `2.0` nats (`87.57%` dev rejection, `100%` fact admission) rejected **`79.903% [78.50, 81.31]`** (`8N`) and **`79.989% [79.25, 80.72]`** (`16N`) of unseen-wrapper chatter (`~80%` by construction under the synthetic `1/5` fact-like offset grammar) with **`100%`** fact admission (`Online` rejected `0%` chatter, admitted `100%` facts).
- **Exact Zero Drift & Memory Efficiency:** All `5` scoped arms recorded exact **`0.0`** untouched-prior drift across **`600/600`** arm-nights, whereas `Uniform KL` had nonzero drift in **`120/120`** arm-nights (overall max `0.839171`; endpoint maxes `0.585274` at `8N` and `0.776566` at `16N`). `Full` retained **`0 B`** replay/anchors plus **`65,536 B`** live Titans state vs **`145,733 B`** (`8N`) and **`292,271 B`** (`16N`) for `Uniform KL`.

## Independent Audit Verification & Optional Doc-Wording Notes
- **Independent Audit (`VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED`):** Read-only cross-family audit (`claudeAgent/claude-sonnet-5-5`) independently recomputed all `48` paired contrasts (`8` primary, `40` exploratory) with stdlib-only Student-t & Holm code from raw JSON, verified `3` source hashes embedded in `dev.json`, verified `dev_sha256` & freeze SHA in `held-out.json` and `held-out.json.started`, confirmed identical seed payloads in `held-out-raw.json` and `held-out.json`, and verified all `6` recorded SHA-256 digests on disk (`dev.json`, `held-out.json`, `held-out-raw.json`, `held-out.json.started`, `prefreeze-pytest.log`, `pytest.log`).
- **`0` Critical / `0` High / `0` Medium Findings (`2` Optional Doc-Wording Low Notes):**
  1. Surface held-out `Online 8N revised = 33.75%` (below `40–75%` band) and the `3` individual dev exceptions upfront in the opening paragraph (currently at lines `33` and `46–54` of the report).
  2. Print `-0.63` or `-0.625` (instead of half-even `-0.62`) for `Full minus Mask-Only` `16N` revised, and label the `"Max drift"` column as `"max over seeds"`.
- **Honest Disclosed Scope Caveats:** Held-out Wake Gate rejection (`~80%`) holds by construction under the synthetic `1/5` fact-like offset grammar, active erasure (`beta = 0.5`) remains unresolved on both primary metrics, and only the Titans teacher-path contrast is resolved.

## Diff Scope & Verification
- **Post-Freeze Diff (`279903f..3fbfb4f`):** Touches ONLY `docs/three-tier-hard-unsaturated.md` (`git diff 279903ffa78fd94b40686afc76a20dd3047468a1..HEAD -- src/ test/` is `0` bytes).
- **Full Pytest Suite (VPS CPU):** **`206 passed, 0 failed, 0 skipped in 163.14s (0:02:43)`** (`VPS-AUDIT-CLAUDE-THREE-TIER-HARD-UNSATURATED`; author run `356.56s`).
- **Hygiene:** Clean working tree, zero tracked `runs/` files (`.gitignore`d), zero PII or local paths in tracked files/diffs, and GitHub noreply identity verified across `279903f~3..HEAD`.
