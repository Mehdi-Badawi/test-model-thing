> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-r10-stability-multitoken` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `90ea6860bfe7f331d23a390d8201e77591095abe` *(docs-only remediation over `f89cffb` and code+test freeze `86e04a3f6764be1b6d11a44871539fb586f7921f`; `git diff 86e04a3f6764be1b6d11a44871539fb586f7921f..HEAD -- src/ test/` is `0` bytes; `f89cffb..HEAD` touches ONLY `docs/distraction-r10-stability-multitoken.md` [`+12/-8`]; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Final Re-Audit Verdict:** **`PASS WITH FINDINGS` (no blockers)** (`R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN`, `claudeAgent/claude-sonnet-5-5`, **`120 passed in 367.81s (0:06:07)`** Host R WSL1 CPU with compiled MLX CPU env vars; Hydrogen remediation `90ea686` **`120 passed in 677.12s (0:11:17)`**)

# PR Title: Seed-Stable R10 Content Gate & Multi-Token Wrapper Audit (`docs/distraction-r10-stability-multitoken.md`)

## Summary & Held-Out Results (`5` Seeds: `440, 451, 462, 473, 484` at `10x`)
- **`R10-stable` Acceptance Checks (`3` Met, `1` Partially Open `M1`):**
  - **Hard IFR (mean of seeds):** **`1.1727`** (`>= 0.9500` threshold **Met**; seed `451` rose from `0.3755` `R10` to `1.1238` `R10-stable`).
  - **Mixed fixed-answer chatter rejection (lowest seed):** **`99.58%`** (`>= 99.5%` threshold **Met**; seed `473` `99.58%`, remaining `4` seeds `100.00%`).
  - **Mixed novel recall (lowest seed):** **`100.00%`** (`>= 75%` threshold **Met** across all `5` seeds).
  - **Hard stable recall (lowest seed):** **`90.00%`** on seed `451` (up `+20.00 pp` from `70.00%` `R10`, still below the `95%` per-seed floor -> `M1` explicitly marked open; Mixed stable recall `90.00%` on seed `462`).
- **Wrapper Invariance & `FirstToken` Control:**
  - Passes single-token rekeying, variable-length prefix (`1–4` tokens), body truncation (`0` admissions), and unfamiliar-label swap checks; real `R9 FirstToken` control (`dev` seed `11`, `held-out` seed `440`) produces `0` rekeyed admissions when wrappers shift by one token.
- **Docs Remediation & Open Findings (`M1–M2` & `L1–L3` Accurately Framed):**
  - Preserves all **`84`** table lines and **`97`** SHA-256 digest lines completely unchanged vs `f89cffb`.
  - **`M1` (Open):** Discloses seed `451` `90.00% < 95%` Hard floor honestly without changing thresholds or inventing numbers.
  - **`M2` (Open, Follow-Up Running):** Discloses that `R10-stable` bundles matched caps, balanced focus replay, `0.60x` peak stream learning rate (`src/tmt/runtime/distraction_benchmark.py#L332-L336`), and the `12`-consecutive-cycle cadence gate while comparators retain `1.0x`, and notes no cadence-matched adversarial chatter control was included (`R-W24-RESCUE-GROK-R10-FACTORED-ABLATION` runs that isolation separately).
  - **`L1–L3`:** Names single seeds (`11` dev, `440` held-out), `-DevComparators` reproduction flag, untracked helper scripts, and `runs/` caveat.

## Verification & Hygiene
- **Final Cross-Family Re-Audit (`R-REAUDIT-CLAUDE-R10-STABILITY-MULTITOKEN`):** **`120 passed in 367.81s (0:06:07)`** (`0` failed, `0` skipped, **`PASS WITH FINDINGS`**, zero blockers).
- **Hygiene:** `git diff 86e04a3f6764be1b6d11a44871539fb586f7921f..HEAD -- src/ test/` is `0` bytes; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `origin/main..HEAD` (`0` `.local` ancestors); `git ls-files runs/` lists `0` files; clean tree, zero PII or local paths.
