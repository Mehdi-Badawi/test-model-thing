> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-joint-lwf-pareto` *(local approved branch; push to fork before opening PR)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/three-tier-pareto-recovery` `fdfdf6c`)*
> - **Commit SHA:** `c4ace72e66f51b7c2ff3f911ca34da8063dd9801` *(freeze commit `6a16674caa7472d630bdb3f5b0681b35454eb7e9` strictly precedes `THREE-TIER-JOINT-LWF.md` `+299` lines with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 0 Medium / 4 Low)

# PR Title: Benchmark joint-step wake/LwF consolidation and 10%-buffer hybrid sleep against the 3-tier Pareto wall

## Summary
- Evaluates dev-frozen `Joint zero` (`0 B` prior buffer), `Joint hybrid` (`3,156 B` = `3/32` = `9.375%` of `33,664 B` full Sleep KL buffer), and `Joint staged` (`3,156 B`) under exact `128` slow optimizer updates across 7 held-out seeds `(44..111)` and 2-night sequential stress `(44, 55, 66)`.
- Reports an honest **1-night Pareto wall negative** (`Joint zero` `57.14 ± 13.71%` prior / `85.71 ± 7.83%` wake; `Joint hybrid` `41.96 ± 16.42%` / `92.86 ± 7.59%`; `Joint staged` `41.07 ± 15.67%` / `91.07 ± 13.91%`; `168/224` fact writes, `0/112` rare writes) alongside a **2-night protection advantage** for `Joint hybrid` vs `zero`/`staged` (`0/48` Night-2 rare writes and `4.17% -> 100.00%` Morning-1 to Morning-2 revised recall vs `8/48` rare writes on `zero`/`staged` and `83.33%` Night-1 unchanged retention).

## Diff Scope vs `fdfdf6c`
- Pre-freeze implementation commits + post-freeze doc `THREE-TIER-JOINT-LWF.md` (`+299` lines). `runs/` absent, `git status --ignored` and `git diff --check` clean, zero PII/machine paths/emails/control bytes.

## Verification
- **Full Pytest Suite:** `168 passed in 79s` (independent CPU audit).
- **Independent Audit Reproduction & Math/Byte Audit:**
  - Verified exact byte accounting (`1,052 B` per episode: `3,156 B / 33,664 B = 9.375%`), loss/gradient/parameter/optimizer non-finite rollback & `allow_nan=False`, zero label leakage, and exact reproduction of all 7 held-out 1-night seeds `(44..111)`, 6 controls, and 2-night `(44, 55, 66)` stress numbers.

## Low Audit Disclosures (`L1`–`L4`)
1. **2-night control comparison (`L1`):** No joint arm beats the baseline `CE 72/56` control on the 2-night probe overall (`CE 72/56` also holds `0/48` rare writes, `100%` revised Morning-2, and `100%` Morning-2 prior vs `Joint hybrid` `70.83%`), except on Night-1 unchanged retention (`Joint hybrid` `83.33%` vs `CE 72/56` `41.67%`).
2. **Held-out split reuse & overlap (`L2`, `L4`):** Seeds `44..111` were previously used to evaluate the 6 control arms in `THREE-TIER-PARETO.md`, and 2-night seeds `44..66` overlap the 7-seed 1-night set (`n=3` non-independent).
3. **Command redirect location (`L3`):** Reproduction CLI examples redirect `> joint-lwf-search.json` to repo root rather than gitignored `runs/`.
