> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-multi-shift-t4` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/temporal-wiki-format-agnostic` `49d9cd3`)*
> - **Commit SHA:** `d70ea1adc57980057ca01725dcac4d70f409fda7` *(strict docs-only diff in `docs/temporal-wiki-multi-shift-t4.md` over code/test freeze `ac4e840acd8c345f3b586fde45e8fa739c0085b8`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `ac4e840..d70ea1a`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`147 passed, 0 failed, 0 skipped in 200.88s (0:03:20)`** VPS CPU; remediation `339.48s`; initial audit `212.20s`; `M1` & `L1–L4` closed cleanly; all `3` SHA-256 digests verified on disk)

# PR Title: Sustain `Salience Micro-Replay` gains through four sequential `T0 -> T4` TemporalWiki shifts (`docs/temporal-wiki-multi-shift-t4.md`)

## Summary & Held-Out (`5` Fresh Seeds `909, 920, 931, 942, 953`) VPS CPU Results
- **Work Parity & Compact Retention Budget:** Across all `4` shifts (`T1–T4`), every arm received **`1,800` observed arrivals, `5,400` slow-gradient rows, and `1,800` slow updates** per seed (`Streaming Hybrid` & `Full Sleep KL` disclosed with `1,800` fast wake updates). `Salience Micro-Replay` peaked at **`17,955 B`** (`<= 25,000 B` cap = `13.846%` of `CE-only Replay` `129,672 B` and `0.457%` of `Full Sleep Uniform KL` `3,926,180 B`).
- **T4 Accuracy Dominance vs Row-Matched Controls (with Unseen BPB Tradeoff):** Against row-matched `Joint CE Online` on `T4` (`n=5` paired nominal Student-t CIs):
  - **Unchanged Recall:** **`61.67%`** (**`+36.46 pp [29.68, 43.24]`**; exceeds shared `T0` baseline `50.00%` following extra replay exposure — see caveats below)
  - **Revised Recall:** **`57.36%`** (**`+9.72 pp [1.33, 18.12]`**)
  - **Re-Revised Latest Recall:** **`58.75%`** (**`+14.79 pp [11.44, 18.14]`**)
  - **Prose BPB Tradeoff:** Unseen BPB **`5.425`** (**`+0.624 [0.552, 0.696]`**) and learned BPB **`3.657`** (**`+0.504 [0.352, 0.657]`**) — motivating Wave 24 3-point + prose-anchor follow-up.
- **Zero-Leakage & Relabeling Invariance:** `0` shared NFKC `4`-word windows across all `5` shifts vs cloze prompts and unseen prose, balanced option counts, and `test_relabeling_preserves_all_shift_batches_and_refresh` passing under full-vocab permutation.

## Docs Remediation & Final Re-Audit Closure (`0` Crit / `0` High / `0` Med / `0` Low)
- **`M1` Closed (Rate-Grid Upper Edge):** Disclosed upfront that `4/7` arms (`Salience Micro-Replay`, `Selective Rolling LwF`, `CE-only Replay`, and `Full Sleep KL`) selected `0.006`, the upper edge of the two-point `{0.003, 0.006}` grid (`3/7` picked `0.003`), so baselines may be under-tuned and gaps could narrow on a wider grid (left to future work).
- **`L1–L4` Closed:**
  - Disclosed per-step **weight-mass asymmetry** (`2.0` per replay row and `1` or `8` per arrival vs `1.0` per row for comparators) AND placed the T4 `61.67% > T0 50.00%` extra-exposure caveat directly beside the T4 headline.
  - Disclosed the harmless `0`-byte `interrupted-dev.jsonl` alongside the complete 3-seed `(11, 22, 33)` `dev.jsonl`.
  - Softened `"exclude zero"` wording to explicit **unadjusted** nominal 95% `n=5` Student-t intervals across `7` metrics x `6` comparators x `4` snapshots on one synthetic corpus, plus rounding/serialization tie disclosures (`31.875`, `58.125`, `30.625`) and initial audit provenance.

## Diff Scope & Verification
- **Post-Freeze Diff (`ac4e840..d70ea1a`):** Touches ONLY `docs/temporal-wiki-multi-shift-t4.md` (`git diff ac4e840acd8c345f3b586fde45e8fa739c0085b8..HEAD -- src/ test/` is `0` bytes; `e62cc35..d70ea1a` prose-only `10` insertions / `2` deletions preserving all tables, CIs, and digests).
- **Verified SHA-256 Digests on Disk:**
  - `dev.jsonl`: `812085229cfbd5dec000e478355e237b88fb6b431f308f82290167240699a1c5`
  - `held-out.jsonl`: `e67d0eae79e93cbb7175ec5e110d070d7a237371dc2999ef429ae2103465c86c`
  - `pytest.log`: `78f2bfef5f75613557aec220e7e1c7af7b2b3351d78bfc036631e7161bc0df93`
- **Full Pytest Suite (VPS CPU):** **`147 passed, 0 failed, 0 skipped in 200.88s (0:03:20)`** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-MULTI-SHIFT-T4`; remediation `339.48s`; initial audit `212.20s`).
- **Hygiene:** Clean working tree at `d70ea1adc57980057ca01725dcac4d70f409fda7`, zero tracked `runs/`, zero PII or local paths, and GitHub noreply identity verified across commits.
