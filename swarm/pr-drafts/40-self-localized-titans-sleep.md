> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/self-localized-titans-sleep` *(local approved branch; push to fork before opening PR)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/meta-titans-multisession` `9ed8bc6`)*
> - **Commit SHA:** `47083fa0d1added70011763ac32c97b41ceabbd2` *(freeze commit `a635646ec2ffaa473bfb22a06fecddc24cbd083d` precedes `docs/self-localized-titans-sleep.md` with zero `src`/`test` edits post-freeze)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 3 Medium framing caveats / 4 Low)

# PR Title: Add label-free self-localized Tier-2 -> Tier-3 Meta-Titans sleep plasticity

## Summary
- Closes the oracle-scoping caveat (`L1`) from `feat/meta-titans-multisession` (`9ed8bc6`) by replacing oracle slot/entity tags in `sleep()` with purely observation-driven `local.plan()` localization across three frozen candidates (`tagged_df10_all`, `grad_k16`, `anchor_k16_w05`).
- All three label-free arms match the oracle upper bound identically across all `120` held-out arm-night-curriculum records (`seeds 44..88`): **`100%` localization precision & recall** (`16` rows/record), **`0.0` untouched-prior drift**, **`64` updates/night**, **`80.31%` Disjoint N4**, **`73.21%` Shared N4**, and `S3` revised `5.00% -> 42.50%` (obsolete `92.50% -> 52.50%`).

## Diff Scope vs `9ed8bc6`
- Adds self-localization runtime paths (`src/tmt/runtime/titans_localization.py`, `src/tmt/runtime/titans_self_localized.py`), modular sleep helpers (`src/tmt/runtime/consolidation.py`), leakage tests, and `docs/self-localized-titans-sleep.md` (`+241` lines committed strictly post-freeze at `47083fa`). Zero tracked `runs/` bloat, zero PII/local paths/control characters.

## Verification
- **Full Pytest Suite:** `126 passed in 134.14s` (independent CPU audit).
- **Independent Audit Reproduction & Leakage Guard:**
  - Verified `test_raw_stream_matches_baseline_contexts_and_queries` and `test_four_nights_with_forbidden_facts_and_heldout_wrappers` (`local.plan()` takes only `RawWake` arrays, pretraining DF stats, raw query history, and model weights; zero ground-truth `Session.facts`, slot IDs, or held-out wrapper leakage).
  - Full held-out re-run (`seeds 44..88`) reproduced all `120/120` records with **`0` mismatches** against oracle across every shared metric (`0` anchor queries).

## Audit Disclosures (`M1`–`M3`, `L1`–`L4`)
1. **Structural vocabulary separation (`M1`):** Pretraining entities use token IDs `64..143` whereas evaluation entities come from `144..215`, so evaluation entity tokens have pretraining document frequency `0` while wrapper tokens have high frequency. Follow-up work should validate against shared pretrain/eval vocabulary.
2. **Count prior (`M2`):** `grad_k16` uses `top_k=16`, matching `FACTS_PER_NIGHT=16` (`k=24` tied on dev).
3. **Held-out generalization scope (`M3`):** Entity pools and the 4 evaluation wrapper pairs remain fixed across dev `(11..33)` and held-out `(44..88)` (varying seed and stream permutation only).
4. **Low notes (`L1`–`L4`):** `docs/self-localized-titans-sleep.md:241` noting unrun independent reviews is superseded by this audit; SHA-256 artifact hashes in lines `231–233` are excluded from git (`runs/` ignored); `consolidation.py` refactor causes minor numerical diffs vs `9ed8bc6` baselines (`sleep_step` permits empty `trainable_tokens`, covered by tests).
