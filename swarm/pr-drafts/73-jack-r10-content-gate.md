> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-r10-content-gate` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `3ec32ce23397b5ad303f4ff87ffbe997aa78509f` *(strict docs-only diff in `docs/distraction-r10-content-gate.md` [+11/-7 vs `0601fb5`, zero changed `|` table lines] over freeze `35533a8`; all `8` distinct SHA-256 hashes identical; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `35533a8`, `0601fb5`, `3ec32ce`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-REAUDIT-CLAUDE-R10-CONTENT-GATE`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, all `7/7` prior findings `M1–M2` & `L1–L5` closed; **`110 passed, 0 failed in 326.86s (5:26)`** Host R WSL1 CPU; remediation `289.96s`; initial audit `270.44s`)

# PR Title: Benchmark wrapper-agnostic R10 content gate and qualify Seed-55 & Mixed-10x disclosures (`docs/distraction-r10-content-gate.md`)

## Summary & Held-Out (`44, 55, 66`) Host R CPU Results
- **Wrapper-Agnostic Content Gate (`R10`):** Recovers Hard `10x` IFR to **`0.9371`** (`R10` default, below `0.9500` target; vs `R9` `0.7610`) and **`1.0450`** (`R10-matched-schedule`), both with **`100%` Hard revision recall** and **`100%` Hard chatter rejection**. Standard rejection is **`100%`** (`1.1144` `10x` IFR), same-wrapper cross-paraphrase achieves **`100%` revision & novel recall** (`1.0309` `10x` IFR), and **`60/60`** invariance checks pass exactly under wrapper rekeying and partition-label shuffling (while honestly abstaining `0` unfamiliar arrivals at the persistent same-wrapper boundary).
- **Seed-55 Hard Instability (`M1`) & Mixed `10x` Leak (`M2`):** Mixed `10x` hits `98.52%` fixed-answer / `100%` competing rejection (`50%` novel recall, `0.9183` IFR). Follow-up remediation & stability sprint launched on `origin/feat/jack-r10-content-gate` (`R-W21-CODEX-R10-STABILITY-MULTITOKEN`).

## Verified Audit Closures (`M1–M2`, `L1–L5`)
1. **`M1` (Seed-55 Hard `10x` Forgetting):** Explicitly reports that default `R10` Seed-55 Hard `10x` stable recall fell **`97.5% -> 67.5%`** (stable NLL `0.058 -> 0.334`, **`-0.2768`** delta driving the `0.9371` IFR miss) vs `R10-matched-schedule` **`100%`** stable recall (`0.0033` NLL), noting the `89.17%` mean hides seed-level instability.
2. **`M2` (Mixed `10x` Leak & Novel Drop):** Discloses `R10` trained on **`7–38/720`** `standard_noise` arrivals per seed at Mixed `10x` (`~3.2%` dev / `~1.5%` held-out vs `100%` rejection for `R9`/`R7` on both splits), and held-out Mixed `10x` novel recall dropped to **`50%`** (`R10`) vs **`100%`** (`R9`).
3. **`L1–L5` & Provenance:** Scopes the first-token positive control to eligibility-flip counting (noting end-to-end invariance ran on `R10`, outside known-leaky `R9 FirstToken` scope), specifies wrapper perturbations edit only single token `prompt[0]` (multi-token/variable-length untested; `AssertionCodec.parse` raises `ValueError` outside the two grammars), pairs `8.33%` novel/important probe rate with `6.25%` chatter rate at the persistent boundary, lists dev grid (`recent1`, `wake4`, `kl3`, `kl6`), updates column 6 to `"fixed-answer Standard chatter rejection"`, and cites `R-AUDIT-CLAUDE-R10-CONTENT-GATE` (`110 passed in 270.44s`).

## Diff Scope & Verification
- **Post-Freeze Diff (`35533a8..3ec32ce`):** Touches ONLY `docs/distraction-r10-content-gate.md` (`+11/-7` vs `0601fb5`, zero `src/`/`test/`/`scripts/` edits, `0` changed table lines).
- **Full Pytest Suite (Host R WSL1 CPU):** `110 passed, 0 failed in 326.86s (5:26)` (`R-REAUDIT-CLAUDE-R10-CONTENT-GATE`; remediation `289.96s`; initial audit `270.44s`).
- **Hygiene:** Zero tracked `runs/` files, zero drive/home paths or emails, and noreply author/committer verified across `35533a8`, `0601fb5`, `3ec32ce`.
