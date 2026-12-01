> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/three-tier-unified-cl` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `8fe3d20c15e17a7e18290e2fbeecac1956f5f653` *(strict docs-only diff in `docs/three-tier-unified-cl.md` over freeze `5bf48b2`; zero `src/` or `test/` edits; all tables identical across `7337709`, `4cef924`, and `HEAD`; both SHA-256 digests verified on disk; noreply identity `313264730+Mehdi-Badawi@users.noreply.github.com` on all 4 branch commits)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-THREE-TIER-UNIFIED`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `7/7` prior findings `M1–M2` & `L1–L5` closed; **`201 passed, 0 failed, 0 skipped in 71.52s`** VPS CPU; remediation `76.57s`; initial audit `99.81s`)

# PR Title: Prototype 3-tier unified CL pipeline with explicit saturation and generator-matched Wake Gate disclosures (`docs/three-tier-unified-cl.md`)

## Summary & Held-Out (`211..255`) VPS CPU Results
- **3-Tier Unified Prototype:** Pairs label-free Wake Gate filtering (`87.34%` 4N / `87.41%` 8N chatter rejection vs `100%` fact admission) with live Titans Tier-2 state (`65,536 B`, `0 B` retained replay buffers or prior-anchor copies) and scoped embedding consolidation, holding **`100%`** unchanged-prior accuracy with exact **`0.0` embedding-level drift** across `5` fresh seeds `(211..255)`.
- **Honest Non-Separation Under Saturation:** Five of six arms saturate at or near `100%`, dev selection tied across erasure strengths (`beta=0.0`, so active erasure was never exercised on held-out), Titans tied its matched ablation on every accuracy metric, and `Selective LwF` without Titans shifted 8N revised `+5.0 pp [-3.5, +13.5]`. *(Follow-up non-saturated stress launched in `VPS-W21-CODEX-THREE-TIER-HARD-UNSATURATED`.)*

## Verified Audit Closures (`M1–M2`, `L1–L5`)
1. **`M1` (Generator-Matched Wake Gate Scope):** Clarifies that `routine_surprisal` fits the Wake Gate on `_chatter_wrapper`—the same synthetic generator used by `raw_stream` for evaluation chatter (`12.5%` fact-like offsets `1–4` cap rejection around `~87.5%`, dev thresholds `2.0` & `3.0` tie at balanced `0.93627` broken toward `3.0`)—establishing marker detection on this generator rather than OOD transfer.
2. **`M2` (Saturated Benchmark Qualification):** Qualifies headline comparisons to state that `5/6` arms saturate near `100%` and held-out `beta=0.0` leaves active erasure untested, so the tie reflects benchmark saturation rather than proving zero Titans effect.
3. **`L1–L5` & Provenance:** Places once-per-night teacher refresh at `three_tier_unified.py:302`, defines `Uniform KL` as `use_teacher=1, use_anchor=0` (`line 305`), scopes the leak test (`Full` arm, dev seed `11`, `2` nights, `2` steps, `beta=0.25`), notes `DEV_SHA256` (`benchmark_three_tier_unified.py:133`) is a recorded constant rather than runtime-checked, notes ignored auxiliary `runs/wave18/` files, re-verifies `dev.json: 450c7507…61ae` & `held-out.json: 0bd82388…2923`, and cites initial audit `VPS-AUDIT-CLAUDE-THREE-TIER-UNIFIED` (`201 passed in 99.81s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`5bf48b2..8fe3d20c`):** Touches ONLY `docs/three-tier-unified-cl.md` (`100` added lines; zero `src/` or `test/` changes vs `5bf48b2`).
- **Full Pytest Suite (VPS CPU):** `201 passed, 0 failed, 0 skipped in 71.52s` (`VPS-REAUDIT-CLAUDE-THREE-TIER-UNIFIED`; remediation `76.57s`; initial audit `99.81s`).
- **Hygiene:** Zero tracked `runs/` files, zero PII/local paths, and noreply identity verified on all four branch commits.
