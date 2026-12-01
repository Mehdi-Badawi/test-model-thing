> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-temporal-wiki-dim512` *(pushed on `origin`; note `M1` history cleanup: rebase/squash the `3` pre-freeze `.local` ancestor commits `84cfb17, f9e217d, e50a855` onto noreply identity before any public/upstream PR)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `e9d595d9f61b125619be58fabb3ff7dba64ce679` *(strict docs-only diff in `docs/mlx-metal-temporal-wiki-dim512.md` over freeze `0b074750b83c18ee05c18fb3b17eb4d2d84e5f76`; all `94` table lines / `300` metric cells / `12` payload rows & `4` SHA-256 lines untouched vs `e91088a`; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` on `e91088a` & `e9d595d`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-REAUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `4/4` prior findings `M1` & `L1–L3` closed; **`277 passed, 0 failed, 0 skipped in 189.52s (0:03:09)`** Host R WSL1 CPU [concurrent; cleaner reference `221.86s` initial audit]; remediation `159.70s`; Metal GPU original `277 passed in 38.30s`)

# PR Title: Benchmark native Metal BPE TemporalWiki dim=128/256/512 micro-replay scaling and disclosures (`docs/mlx-metal-temporal-wiki-dim512.md`)

## Summary & Held-Out (`99, 110, 121`) Metal GPU (`Device(gpu, 0)`) Results
- **Honest Negative/Mixed Scaling Result:** Across `dim=128/256/512` multi-architecture (`tmt0`, `tmt1`, `gdn`, `cms`) native Metal BPE TemporalWiki sweeps on `(99, 110, 121)`, no configuration cleared both `60%` T2 accuracy gates on the 3-seed mean (`tmt0` `dim=512` micro-replay reached **`40.3 +/- 19.2%`** unchanged and **`19.4 +/- 2.4%`** revised, synthetic T1 probe near chance).
- **Exact Footprint Accounting:** Micro-replay retained payload measured **`~0.13%` (`0.129–0.135%`)** of Full Sleep memory (`4,102–4,286 B`), which corresponds to **`76.6–80.1%`** of a `5,352 B` 1:1 CE-only replay buffer (`src/tmt/runtime/metal_temporal_wiki.py:325`). *(Strong-T0 >=75% follow-up active in `MAC-W20-CODEX-MLX-STRONG-T0-TEMPORAL-WIKI`.)*

## Verified Audit Closures (`M1`, `L1–L3`)
1. **`M1` (Branch History Hygiene Note):** Documents `.local` ancestors `84cfb17`, `f9e217d`, `e50a855` predating the freeze & `e91088a` in `"Audit provenance and branch history"`, noting history must be squashed/rebased onto noreply identity before any public or upstream PR (not blocking fork PR Draft `#75`; re-run integrity check if rewritten).
2. **`L1` (`~0.13%` vs `2%` Test Bound):** Removes stale `"sub-2%"` wording in favor of measured `~0.13%` (`0.129–0.135%`, table min/max `0.129–0.134%`), clarifying `< 2%` is the unit-test upper bound at `test/runtime/test_metal_temporal_wiki.py:71` (`resident_to_sleep_payload_pct < 2`).
3. **`L2` (`76.6–80.1%` CE-Buffer Denominator):** Explicitly verifies & reports `4,102 / 5,352 = 76.6%` to `4,286 / 5,352 = 80.1%` (`resident_to_ce_episode_payload_pct`).
4. **`L3` & Audit Provenance:** Clarifies Full Sleep is memory-measurement-only (T2 accuracy unreported) and cites initial audit `R-AUDIT-CLAUDE-MLX-TEMPORAL-WIKI-DIM512` (`APPROVED WITH RESERVATIONS`, `277 passed in 221.86s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`0b074750..e9d595d`):** Touches ONLY `docs/mlx-metal-temporal-wiki-dim512.md` (`94` table lines, `300` cells, `12` payload rows, `4` SHA-256 lines untouched vs `e91088a`).
- **Full Pytest Suite:** `277 passed, 0 failed, 0 skipped in 189.52s (0:03:09)` Host R WSL1 CPU (`221.86s` initial audit, `159.70s` remediation, `38.30s` Metal GPU).
- **Hygiene:** Zero tracked `runs/` files and zero PII/paths/emails (only intentional `M1` note referencing the pre-freeze commit SHAs).
