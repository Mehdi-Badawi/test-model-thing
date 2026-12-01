> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/self-localized-order-sensitive` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/self-localized-any-position`)*
> - **Commit SHA:** `704508baecdc70fc123b2899e91fa97718c12836` *(strict docs-only diff in `docs/self-localized-order-sensitive.md` [`139` added lines over `0de11857`]; `dev.json` `58995c30…` & `heldout.json` `f91bef58…` SHA-256 verified on disk; router hash `4197e5f6…` verbatim; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across last 8 commits)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `5/5` prior findings `M1` & `L2–L5` closed; **`154 passed, 0 failed, 0 skipped in 184.87s (0:03:04)`** VPS CPU; remediation `165.34s`; initial audit `172.40s / 149.81s`; Sonnet sub-review `8/10` no blockers)

# PR Title: Add order-sensitive SequenceRouter self-localized sleep with log-provenance & embargo disclosures (`docs/self-localized-order-sensitive.md`)

## Summary & Held-Out (`155..199`) VPS CPU Results
- **Order-Sensitive Localization & Exact Combined DF Parity:** Verifies operator-reversal sensitivity while preserving the token multiset (`start`/`middle`/`end`) and matches combined context+query DF targets cleanly (`154 passed`).
- **Honest One-Hot `M2` Tie Disclosure:** Wake salience hit **`100%`** held-out N4 recall and **`0.0`** peak prior drift, yet `Top-1/3 Energy`, `DF`, and `Oracle` all tied at `100% / 0.0` because exact one-hot router patterns modify the same 16 key rows — so this benchmark does not establish selector separation over DF or transfer to recurrent Titans Wake *(active follow-up `VPS-W21-CODEX-RECURRENT-TITANS-SELF-LOCALIZE`)*.

## Verified Audit Closures (`M1`, `L2–L5`)
1. **`M1` (Pytest Log Provenance):** Independently verified mtime/timestamps: `runs/wave18/frozen-pytest.log` (`154 passed in 329.81s`, written `22:06:05` after freeze `21:58:54` & held-out end `22:00:08`) vs `runs/wave18/pytest.log` (`154 passed in 362.91s`, written `22:03:06`, started ~`21:57:03` before freeze), accurately scoped as `"began before the freeze"`, plus audit reruns (`172.40s`, `149.81s`) and remediation (`165.34s`).
2. **`L2–L5`:** Embargo wording names `forbid_call` stubs + `Forbidden` inputs matching `test_fit_uses_unlabeled_raw_wake_and_frozen_logits` (dropping stale `Session.__getattribute__` claim on plain tuples and noting the inert monkeypatch); notes `test_router_cannot_use_content_identity` reflects a by-construction property of `SequenceRouter.__call__` reading `tokens == OPERATORS`; records router calibration NLL **`0.0`** (`final_nll = 0.0`, `mean(losses[-12:])`); and fixes formatting before `## Frozen held-out results`.

## Diff Scope & Verification
- **Post-Freeze Diff (`0de11857..704508b`):** Touches ONLY `docs/self-localized-order-sensitive.md` (`139` added lines; zero `src/` or `test/` edits).
- **Full Pytest Suite (VPS CPU):** `154 passed, 0 failed, 0 skipped in 184.87s (0:03:04)` (`VPS-REAUDIT-CLAUDE-ORDER-SENSITIVE-SELF-LOCALIZE`; remediation `165.34s`; frozen `329.81s`; initial audit `172.40s / 149.81s`).
- **Hygiene:** Zero tracked `runs/` files (`.gitignore:25`), zero PII/home paths/emails, noreply identity across the last `8` commits.
