> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-capacity-pareto` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/three-tier-joint-lwf-pareto` `c4ace72`)*
> - **Commit SHA:** `865b518691679771a000cc4096d5ad0d55e040cc` *(freeze commit `9724a11e3f428872367e8d609a0d86d885a3bb45` strictly precedes docs-only diff `+250/-3` in `docs/three-tier-capacity-pareto.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-3TIER-CAPACITY`, `claudeAgent/claude-sonnet-5-5`, **`0` findings remain**, ALL `M1` & `L1–L4` closed)

# PR Title: Evaluate scaled dim=64/128 3-tier Pareto limits and conflict-masked 2-night stress with scope-blind ceilings

## Summary
- Evaluates whether widening hidden capacity (`dim=64`, `dim=128`), conflict-masked Sleep, or decoder-only Sleep breaks the `1`-night 3-tier Pareto wall observed on `feat/three-tier-joint-lwf-pareto` (`c4ace72`), and probes `2`-night held-out revision stress `(44, 55, 66)`.
- **Honest 1-Night Negative:** Widening did not surpass the `1`-night Pareto frontier (`Dim-64 CE 94/34` `83.93%` prior / `66.96%` wake; `Dim-64 full masked` `83.93%` / `66.07%`; best 7-seed mean sum `150.89%` vs `157%` sprint target, while `150%` represents a scope-blind predictor cap with individual seed sums reaching `162.50%`, `156.25%`, and `156.25%`); `dim=128` lowered Night-1 admissions (`158 -> 132/224`), and decoder-only Sleep yielded no 1-night gains.
- **2-Night Stress & Scope-Blind Ceiling Disclosure (`M1` Closed):** `Dim-64 full masked` scored `100%` M2 prior / `100%` M2 revised / `100%` M2 new / `50.00%` M2 unchanged (`0/48` Night-2 rare writes) vs `Dim-12 CE 72/56` (`65.18 / 85.71%` 1-night; `62.50 -> 100%` prior, `91.67 -> 41.67%` unchanged, `16.67 -> 100%` rev, `0/48` N2 rare). `docs/three-tier-capacity-pareto.md` explicitly frames `100 / 100 / 100 / 50` as matching a **scope-blind predictor ceiling** (`a, b` revert to scope-A answers while `c, d` stay opposite), leaving scope-appropriate revision unresolved.

## Closures Verified in `865b518` (`M1` & `L1–L4`)
1. **`M1` (`:13, :139, :281`):** Explicitly states the scope-blind `100 / 100 / 100 / 50` 2-night recall ceiling and why scope-appropriate revision remains unresolved.
2. **`L1` (`:17`):** Discloses the `150%` scope-blind 1-night cap alongside `157%` sprint-target sum, `150.89%` wide 7-seed best mean, and seed-level exceedances (`162.50%`, `156.25%`, `156.25%`).
3. **`L2` (`:27, :62`):** Explains `beta=2` selection (tied on nights passing both dev cells -> lowest total rare writes with earlier-in-grid tie-break).
4. **`L3–L4` (`:44, :48`):** Documents reuse of frozen `dim=12` options for `CE 94/34` (`L3`) and unweighted averaging of `teacher_kl` over all `128` optimizer steps with masked steps contributing `0` (`L4`).

## Diff Scope & Verification
- **Diff vs `c4ace72`:** `9` files changed; post-freeze `9724a11..865b518` touches ONLY `docs/three-tier-capacity-pareto.md` (`+250 / -3` lines).
- **Full Pytest Suite:** `173 passed in 80.8s` on VPS CPU (`VPS-REAUDIT-CLAUDE-3TIER-CAPACITY`; `320` held-out table cells `0` diffs; `0 / 3,156 / 33,664 B` buffer payloads).
- **Hygiene:** Zero tracked `runs/`, `.pt`, or `.env` files; zero hardcoded local paths, emails, secrets, or PII.
