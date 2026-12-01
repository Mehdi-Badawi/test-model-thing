> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/self-localized-any-position` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/self-localized-shared-vocab`)*
> - **Commit SHA:** `c9a4d84166f471f3a8563dac0060998d367c699a` *(strict docs-only diff in `docs/self-localized-any-position.md` over freeze commit `be424cd398a1b0323f8a6ff819b8ca03bae71f50`; zero `src/` or `test/` changes; noreply author)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`, `claudeAgent/claude-sonnet-5-5`, **`0` open findings**, `5/5` prior findings closed, **`145 passed in 160.95s (0:02:40)`** VPS CPU; remediation author run `151.22s`; initial audit `161.11s`)

# PR Title: Benchmark arbitrary-position entity self-localization with combined DF parity and bag-of-tokens scope disclosures

## Summary & Held-Out (`44..88`) Results
- Achieves exact combined context + query document-frequency parity across all `43,008` pretraining docs/seed (`3,072` context = `7.1429%` dedup / `3,840` combined = `8.9286%` additive / `768` query = `1.7857%`) and exact Wake night parity (`36` context, `9` query, `36` union), with interleaved entity and wrapper token IDs and zero entity-label leakage into `Adaptive`, `Fixed top-16`, or `Top-1/3 Energy`.
- **Held-Out `(44..88)` Accuracy & Drift:**
  - `Adaptive`: **`63.04 +/- 9.92%`** Disjoint N4, **`61.82 +/- 8.98%`** Shared N4, `S3` **`12.50 -> 58.12 -> 53.12%`**, **`48.87%` F1** at **`27.70`** peak prior drift.
  - `Fixed top-16`: **`49.87%` F1**, **`65.00%`** Disjoint N4, **`64.21%`** Shared N4 at **`28.28`** peak prior drift (`S3` `49.38%`).
  - `Top-1/3 Energy`: **`65.00%`** Disjoint N4, **`61.96%`** Shared N4 at **`27.63`** peak prior drift; `No-selection DF`: **`96.43%`** Disjoint / **`95.02%`** Shared at **`~40`** peak prior drift; `Oracle`: `100% / 0.0` drift.

## Honest Limitations & Verified Closures (`M1–M2`, `L3–L5`)
1. **`M1` (Architectural Identity & Pretrained Key Knowledge):** Explicitly classifies exact `start / middle / end` parity (`63.04% / 61.82%`) as an **architectural identity by construction** (`nn.Embedding` with no positional signal + `mx.sort` + orderless bag-of-tokens sum) rather than evidence of learned positional invariance, and states clearly it does NOT transfer to order-sensitive natural language; discloses matched-vocab pretrained key knowledge inside the frozen `sigmoid(16*embed[0])` gate.
2. **`M2` (Reference Target, Fixed top-16 Comparison & DF Tradeoff):** Classifies the `60%` target as descriptive only (no selection or acceptance role), adds direct comparison vs `Fixed top-16` (matching/beating `Adaptive` on F1, Disjoint N4, and Shared N4), and states the overarching tradeoff vs no-selection `DF` (`~28` vs `~40` peak prior drift for `~30–33 pp` N4 recall loss).
3. **`L3–L5` (Seed 55, Variable Night Sizes & Hedged Framing):** Discloses Seed `55`'s degenerate `50.00%` scores alongside its nightly fact counts `(20, 8, 16, 12)`, notes variable N4 sizes (`8–20` unstratified, capping `Fixed top-16` at `80%` localization recall on `20`-fact nights), cites completed Sonnet 5.5 audit `VPS-AUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`, and hedges selected-arm framing appropriately.

## Diff Scope & Verification
- **Post-Freeze Diff (`be424cd..c9a4d84`):** Touches ONLY `docs/self-localized-any-position.md` (zero `src/` or `test/` changes vs freeze `be424cd`).
- **Full Pytest Suite:** `145 passed in 160.95s (0:02:40)` on VPS CPU (`VPS-REAUDIT-CLAUDE-SELF-LOCALIZED-ANYPOS`, `0` failed, `0` skipped; remediation run `151.22s`; initial audit `161.11s`).
- **Hygiene:** Zero tracked `runs/` files and zero PII, paths, or personal email leaks (`05fa87f` & `c9a4d84` use GitHub noreply identity).
