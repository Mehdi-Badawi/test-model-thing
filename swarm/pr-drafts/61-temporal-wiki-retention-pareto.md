> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-retention-pareto` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/temporal-wiki-strong-t0`)*
> - **Commit SHA:** `d7b2c1c537ff0bee38e06c9c0cf69be82ed4886e` *(strict docs-only diff in `docs/temporal-wiki-retention-pareto.md` over freeze commit `0e39ec841bfe3e6eeff89ad4fa0af105121761ab`; zero `src/` or `test/` changes; noreply author)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` Medium / `0` Low**, `6/6` prior findings closed, **`133 passed in 190.95s (0:03:11)`** VPS CPU; remediation author run `189.41s`; initial audit `211.10s`)

# PR Title: Benchmark Lead-Stratified Micro-Replay Pareto tradeoff on fresh unseen TemporalWiki seeds

## Summary & Held-Out (`99, 110, 121, 132, 143`) Results
- Evaluates **`Lead-Stratified Micro-Replay`** — explicitly classified as a **benchmark-format-informed upper-bound design** rather than a general format-agnostic CL method — against `10` baseline and continual-update arms across `5` fresh unseen seeds `(99, 110, 121, 132, 143)` with zero `8`-byte and zero `4`-word overlap across templates, answers, and unseen prose (`0.27s` leakage check).
- **Held-Out T2 Fact Recall & Memory Peak:**
  - **`Lead-Stratified Micro-Replay`:** **`67.50%`** T2 unchanged and **`63.33%`** T2 revised (`4/5` seeds cleared both `55%` thresholds; Seed `110` reached `54.17%` revised) at **`30,024 B`** true peak payload (`416 x 72 + 72 B` = **`0.76%`** / `~130.8x` smaller than logit-storing `Full Sleep Uniform KL`'s `3,926,180 B` peak, and **`~4.32x`** smaller than fair `CE-only Replay` at `1,801 x 72 = 129,672 B ≈ 130 kB` excluding unused teacher logits).
  - **Comparators (Unchanged / Revised %):** `Online` (`17.71 / 63.33%`), `Selective Rolling LwF` (`18.54 / 61.04%` at `211,768 B`), `Streaming Hybrid` (`22.08 / 61.88%` at `328,244 B`), `Full Sleep Uniform KL` (`41.25 / 29.38%`), and `Decoupled EWC` (`56.88 / 23.96%`).

## Honest Limitations & Verified Closures (`M1–M3`, `L4–L6`)
1. **`M1` (Memory Denominator Clarification):** Explicitly ties `0.76%` (`~130x`) to logit-storing `Full Sleep Uniform KL` (`3,926,180 B` including two FP16 teacher vectors per row) and adds the direct CE-only denominator (`~130 kB` -> `~4x` reduction).
2. **`M2` (Benchmark-Format-Specific Design & Arrival Replacement):** Classifies `Lead-Stratified Micro-Replay` as a format-informed upper-bound design assuming the target token immediately precedes the first period of the first sentence, where `~90/1,800` arrivals match a lead key and `~60%` of arrivals are replaced by replay rather than trained on directly.
3. **`M3` (Dev Timing Provenance):** Discloses that `dev.jsonl` started (`~20:35:23`) before the freeze commit (`20:47:57`) and finished (`20:56:38`) overlapping held-out, while confirmatory held-out started `6s` after freeze (`20:48:03`).
4. **`L4–L6` (Asymmetric Tuning, Overlap Wording & BPB Tradeoffs):** Discloses asymmetric dev tuning (`~12` variants for Micro-Replay only; inaccurate `"fact CE weights"` phrasing removed), clarifies probe wording edits enforced zero `8`-byte/`4`-word overlap, and calls out Micro-Replay's highest held-out unseen-BPB (`5.345`, widest SD `0.240`) and second-worst learned BPB (`2.971` vs `2.472` Full KL) plus completed Sonnet 5.5 audit citations. *(Cosmetic note `"Cross-family sign-off is pending"` in the doc is superseded by this `APPROVED` re-audit.)*

## Diff Scope & Verification
- **Post-Freeze Diff (`0e39ec8..d7b2c1c`):** Touches ONLY `docs/temporal-wiki-retention-pareto.md` (zero `src/` or `test/` edits vs freeze `0e39ec8`).
- **Full Pytest Suite:** `133 passed in 190.95s (0:03:11)` on VPS CPU (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-PARETO`, `0` failed, `0` skipped; remediation run `189.41s`; initial audit `211.10s`).
- **Hygiene:** Zero tracked `runs/` files and zero PII, paths, or email leaks (`d7b2c1c` and `a87485f` both use GitHub noreply identity).
