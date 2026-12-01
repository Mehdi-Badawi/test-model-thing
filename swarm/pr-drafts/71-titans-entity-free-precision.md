> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-entity-free-precision` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/titans-entity-free-erase` `5e42799`)*
> - **Commit SHA:** `4f56e3738211aee3ea905c2649066af7745ed174` *(strictly touches ONLY `docs/titans-entity-free-precision.md` and `test/runtime/test_titans_entity_free_precision.py` over empty `src/` freeze `64087cd2ebc1234c65f2c827e9bb142f088028f1`; all tables & 4 SHA-256 digests `af0a91a1…`, `dac0e5a5…`, `1d4fa672…`, `18e0271c…` preserved verbatim; noreply identity `313264730+Mehdi-Badawi@users.noreply.github.com`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-ENTITY-FREE-PRECISION`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `5/5` prior findings `M1` & `L1–L4` closed; **`209 passed, 0 failed, 0 skipped in 78.01s (0:01:18)`** VPS CPU; remediation `94.96s`; initial audit `202 passed in 84.06s`)

# PR Title: Benchmark familiarity-gated entity-free Titans conflict detection with freeze-guard tests (`docs/titans-entity-free-precision.md`)

## Summary & Held-Out (`187..264`, `8` Fresh Seeds) VPS CPU Results
- **Honest Negative/Mixed Precision-Recall Tradeoff:** A strictly entity-free whitened lane-consistency familiarity gate reduced N8 false revision flags vs Wave 17 (`300 -> 240` novel, `183 -> 115` unchanged), yet lowered recall (`N4 -16.15 [-29.37, -2.92]`), left seed-mean paired F1 vs Wave 17 spanning zero (`+0.76 [-3.96, +5.49]` N8; `+0.47` pooled), and trailed the untuned **gate-off control** on pooled F1 (`57.19%` vs `54.66%` at N8; `60.48%` vs `55.11%` at N4). Mask-only scored `-3.12 [-7.96, +1.71]` vs Wave 17 N8 revised.
- **Exact Prior Isolation:** Untouched-prior logit drift remained exact **`0.0`** across all `84+224` scored arm-nights.

## Verified Audit Closures (`M1`, `L1–L4`)
1. **`M1` (Deterministic Freeze & Output-Guard Unit Tests, `+7` tests):** Adds `freeze_checkout` temporary-git-repo fixture in `test/runtime/test_titans_entity_free_precision.py`:
   - `test_held_out_rejects_invalid_freeze` tests `3` violations (`dirty`, `untracked`, `wrong SHA`) x `2` entry points (`validate_freeze`, `cli`) = `6` cases asserting `ValueError` and preventing worker startup or output writes.
   - `test_held_out_cli_rejects_output_outside_runs` verifies CLI exit status `2` and diagnostic `"held-out output must be under the ignored runs directory"`.
2. **`L1` (`no_exact_routing` Documentation):** Names the five patched entry points (`_entity_keys`, `prior_reads`, `_update_bank`, `_initial_wake`, `arrivals`), explains why `diagnose_teacher` stays intact, and cites counterfactual checks.
3. **`L2` (Crisp Abstract Metrics):** Cleanly separates pooled F1 (`+0.47`) vs seed-mean paired F1 (`+0.76 [-3.96, +5.49]`), states N8 mask-only `-3.12 [-7.96, +1.71]`, and states upfront that gate-off beat the gated detector on pooled F1.
4. **`L3` (`ln 4` Entropy Plateau & Controls):** Documents the `~1.3863` (`ln 4`) dev plateau (`1.382–1.40` tie making interior `1.382` effectively non-binding) and notes gate-off and equal-weight blend are untuned controls without standalone paired CIs.
5. **`L4` & Audit Provenance:** Cites completed audit `VPS-AUDIT-CLAUDE-ENTITY-FREE-PRECISION` (`APPROVED WITH RESERVATIONS`, report `148af10`, `202 passed in 84.06s`), removing stale `"no external review scores"` text.

## Diff Scope & Verification
- **Diff vs `src/` Freeze (`64087cd..4f56e37`):** Touches ONLY `docs/titans-entity-free-precision.md` and `test/runtime/test_titans_entity_free_precision.py` (`git diff 64087cd..HEAD -- src/` is empty `0` bytes).
- **Full Pytest Suite (VPS CPU):** `209 passed, 0 failed, 0 skipped in 78.01s (0:01:18)` (`VPS-REAUDIT-CLAUDE-ENTITY-FREE-PRECISION`; remediation `94.96s`; initial audit `202 passed in 84.06s`).
- **Hygiene:** Zero tracked `runs/` files, zero PII/local paths, and noreply identity verified.
