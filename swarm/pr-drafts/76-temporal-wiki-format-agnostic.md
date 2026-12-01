> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-format-agnostic` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/temporal-wiki-retention-pareto`)*
> - **Commit SHA:** `49d9cd313f6ad3c2ae37a46b9ac4cf3bc6383be4` *(strict docs-only diff in `docs/temporal-wiki-format-agnostic.md` over freeze `1fa8e1f9445203d1b8d17eb30865262b325cb45a`; zero `src/` or `test/` edits; all `4` tables unchanged vs `fbaca61`; all `6/6` SHA-256 matched on disk in `runs/temporal-wiki-format-agnostic/`; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `fbaca61..HEAD`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `6/6` prior findings `M1–M2` & `L1–L4` closed; **`139 passed, 0 failed, 0 skipped in 220.43s (0:03:40)`** VPS CPU; remediation `222.49s`; initial audit `219.41s / 234.02s`; Sonnet sub-review `7/10` no blockers)

# PR Title: Add token-ID-agnostic Salience Micro-Replay for TemporalWiki and comparability disclosures (`docs/temporal-wiki-format-agnostic.md`)

## Summary & Held-Out (`154..198`, `5` Fresh Seeds) VPS CPU Results
- **Token-ID-Agnostic `Salience Micro-Replay` Breakthrough:** Cleared BOTH T2 accuracy gates on **`5/5`** fresh held-out seeds while training directly on 100% of arrivals: **`83.96%` unchanged** & **`70.62%` revised** (vs format-informed `Lead-Stratified` `62.29% / 52.71%`; comparability disclosures below) at **`17,955 B`** peak retained payload (**`13.846%`** of CE-only Replay, **`28.484%`** of compact-encoded CE-only Replay, **`0.457%`** of Full Sleep Uniform KL).
- **Honest Prose-BPB Tradeoff & Next Experiments:** Unseen BPB rose to **`5.570`** (highest of 8 arms) and learned BPB rose `1.774 -> 2.725`; permuted-template layout stress (`VPS-W20-CODEX-TEMPORAL-WIKI-PERMUTED-BPB`) and 4-shift row-matched `T0->T4` follow-up (`VPS-W22-CODEX-TEMPORAL-WIKI-MULTI-SHIFT-T4`) active on VPS.

## Verified Audit Closures (`M1–M2`, `L1–L4`)
1. **`M1` (Token-ID-Agnostic vs Layout Scope):** Clarifies headline/claims to `"token-ID-agnostic"`; documents full-vocabulary token-ID relabeling invariance tests vs hard-coded `context[:-2]` / `context[-1]` sequence-position layout on one fixed synthetic corpus, explicitly deferring permuted-template robustness.
2. **`M2` (Comparability Disclosure):** Adds bold **Comparability.** paragraph directly beside headline metrics disclosing unequal tuning budget (`8` pilots + `4` replay configs at `2` rates + `3` buffer settings vs baselines) and `3` gradient rows/step vs `1` for most baselines, naming **`Joint CE Online`** as the row-matched control.
3. **`L1–L4` & Provenance:** Documents `transitions` / `target_counts` current-T0 inclusion (`0` eval leakage), lists `rows_per_document=1`, `priority_fraction=0.90`, and `context[:-2]` (`temporal_wiki_micro_replay.py:27,42,53,56`), maps `"Streaming Hybrid"` -> `Low-Peak Streaming Hybrid` & `"Selective Rolling LwF"` -> `Conflict-Masked Selective Rolling LwF` in `held-out.jsonl`, and cites `VPS-AUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC` (`APPROVED WITH RESERVATIONS`, `0/0/2/4`, `139 passed in 219.41s / 234.02s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`1fa8e1f9..49d9cd3`):** Touches ONLY `docs/temporal-wiki-format-agnostic.md` (all `4` tables unchanged vs `fbaca61`, `6/6` hashes verified on disk).
- **Full Pytest Suite (VPS CPU):** `139 passed, 0 failed, 0 skipped in 220.43s (0:03:40)` (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-FORMAT-AGNOSTIC`; remediation `222.49s`; initial audit `219.41s / 234.02s`; author `427.98s`).
- **Hygiene:** Zero tracked `runs/` files, zero `/home/` / usernames / emails / `/tmp/` strings, noreply identity verified.
