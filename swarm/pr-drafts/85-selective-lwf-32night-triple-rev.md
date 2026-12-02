> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-32night-triple-rev` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `f60bb57b215d5a7e0f12cfef10682eed0d8b0577` *(strict docs-only diff in `docs/selective-lwf-32night-triple-rev.md` over code/test freeze `59cab9ff91c384670bdbb094094fee39faffdabb`; `0`-byte `src/` and `test/` diff after freeze; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across all `18` branch commits)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `1` informational Low**, **`261 passed, 0 failed, 0 skipped in 779.28s (0:12:59)`** VPS CPU; author run `1,756.38s`; independent stdlib recomputation of all `52` condition estimates, all `88` paired Holm rows, `5,120` nightly budgets, dev ranking, and all `4` SHA-256 digests on disk)

# PR Title: Evaluate 32-night triple-revision and multi-architecture selective rolling LwF (`docs/selective-lwf-32night-triple-rev.md`)

## Summary & Held-Out (`501–578`, `34.84m`, `5,120` Nightly Budget Checks) VPS CPU Results
- **Honest Unresolved Schedule Superiority (`tmt0`, `64` Slow Updates/Night, `2,048` Total/Arm):**
  - `replay12-strong` improved triple-revised latest recall over `Online` by **`+47.27 pp [+33.27, +61.26]`** (Holm `p = 0.000369`), yet fell short of the preregistered 4-endpoint separation rule (`Revision Holm p = 0.081`, and `Combined` / `Disjoint` intervals crossed zero).
  - Head-to-head schedule comparisons remained unresolved: minimum Holm p-value for `replay12-strong` vs `replay16-plastic` was **`0.30352`**, `replay24-strong` vs `replay12-strong` was **`0.25685`**, and `replay16-plastic` vs `replay24-strong` was **`1.0`**.
- **Dev Calibration & `cms`/`gdn` Multi-Arch Transfer (Params `6,605 / 6,727 / 6,731`):**
  - Rational dev re-ranking ordered `replay12-strong`, `replay24-strong`, `replay24-plastic`, `replay16-plastic` and selected **`replay24-strong`**, transferring `replay12-strong` and `replay24-strong` to `cms` and `gdn`.
  - On triple-revised latest vs `Online`, `cms` Holm p-values were **`0.03148`** and **`0.04843`** (`gdn` **`0.08697`** and **`0.06692`**), while `Combined overall` intervals crossed zero everywhere.
- **Byte Accounting (`Online = 0 B` vs `Selective` vs `Full Uniform KL`):**
  - Each selective arm retained `1,028 B` (start) -> `1,172 B` (end), with teacher snapshots accounted separately (`26,420 / 26,908 / 26,924 B` single snapshot for `tmt0 / gdn / cms`; `52,840 / 53,816 / 53,848 B` two-snapshot peak).
  - `Sleep Uniform KL (100%)` grew from `33,664 B` (`N1` start) -> `1,077,248 B` (`N32` start) -> **`1,110,912 B`** (`N32` end).

## Independent Audit Verification & Informational Low Note (`0` Crit / `0` High / `0` Med / `1` Info Low)
- **Independent Recompute (`VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF`):** Independently recomputed all `52` condition estimates (mean, unclipped & clipped CIs) and all `88` paired rows (mean, raw & Holm p-values; `1` float-noise rounding tie `-6.875 pp` printed `-6.87` due to `-6.874999...`) from raw `matrix.json`, verified `5,120` nightly budget parity (`64` updates/night), confirmed seed non-overlap (`501–578` above `499`, disjoint from dev `(11, 22, 33)` and earlier wave constants), and matched all `4` SHA-256 digests on disk.
- **Informational Low Note:** The `cms` secondary transfer wording (`Holm p = 0.0484` for `replay24-strong`) adjusts across the `4` endpoints within a contrast rather than across multiple contrasts/architectures (already framed as secondary by the preregistration).

## Diff Scope & Verification
- **Post-Freeze Diff (`59cab9f..f60bb57`):** Touches ONLY `docs/selective-lwf-32night-triple-rev.md` (`git diff 59cab9ff91c384670bdbb094094fee39faffdabb..HEAD -- src/ test/` is `0` bytes).
- **Full Pytest Suite (VPS CPU):** **`261 passed, 0 failed, 0 skipped in 779.28s (0:12:59)`** (`VPS-AUDIT-CLAUDE-32NIGHT-TRIPLE-REV-LWF`; author run `1,756.38s`).
- **Hygiene:** Clean working tree at `f60bb57b215d5a7e0f12cfef10682eed0d8b0577`, zero tracked `runs/`, zero PII or local paths, and GitHub noreply identity verified across all `18` branch commits.
