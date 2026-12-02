> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-bpe-prose-general-conflict` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `a051b5108fdb73b0b8fcd600257fd9068ed2b97a` *(docs-only remediation over `6db8108d0136267db7bafbd0c82a18f85b38fecb` and code+test freeze `57dd06b8134244d00d1d5f2a39918101dbfb917b`; `git diff 57dd06b8134244d00d1d5f2a39918101dbfb917b..HEAD -- src/ test/` is `0` bytes; `6db8108..HEAD` touches ONLY `docs/distraction-bpe-general-conflict.md` [`+9/-3`]; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Final Re-Audit Verdict:** **`APPROVED`** (`R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`141 passed in 480.62s (0:08:00)`** standalone Host R WSL1 CPU with compiled MLX CPU env vars; remediation author run **`141 passed in 541.74s (0:09:01)`**)

# PR Title: General BPE Prose R11 Conflict Gate (`docs/distraction-bpe-general-conflict.md`)

## Summary & Held-Out Results (`6` Seeds: `601, 612, 623, 634, 645, 656`)
- **Revision-Gated Memory Writes (`R11` vs `R8` and `R8-Conflict`):**
  - At `10x` (`9,600` paid token updates/arm), `R11` recalled **`158/384`** fresh contested revisions (`+41.146 pp`, 95% Student-t CI `[34.532, 47.759]`) and **`152/384`** repeated-stale contested revisions (`+39.583 pp`, `[33.304, 45.863]`) vs **`0/384`** for both baselines.
  - Explicitly framed in `docs/distraction-bpe-general-conflict.md`: `R11` receives sidecar verified-revision metadata that `R8` and `R8-Conflict` do not see (no revision-aware `R8` control was included in this study; follow-up `feat/jack-bpe-rev-aware-r8-control` isolates that control separately), so the recall gains reflect the combined effect of the source contract and the `R11` rule.
- **Wrong & Stale Write Suppression vs Inference Residuals:**
  - `R11` wrote **`0 of 31,104`** wrong chatter arrivals and **`0 of 8,064`** stale arrivals across the six regimes at `10x` (stale arrivals occurred only in the two contested regimes; the four non-contested regimes record `0/0`).
  - On the singleton wrong-arrival attack across six seeds at `10x`, `R8-Conflict` wrote `48/960` and `R8` wrote `96/960` vs `0/960` for `R11` (multi-occurrence attack: `R8` wrote `1,920/3,840`, while `R8-Conflict` and `R11` wrote `0`). At inference, wrong targeted completions surfaced for `R11` (`2/384` @ `5x`, `3/384` @ `10x` singleton; `2/384` @ `10x` multi-occurrence) vs `0/384` for `R8-Conflict`.
  - On standard chatter at `10x`, `R11` gained `+0.716 [0.547, 0.884]` arithmetic IFR (`0.749` mean vs `0.033`); on repeated-stale edits, geometric IFR ratio vs `R8-Conflict` was `0.777 [0.620, 0.975]` with unchanged recall `93.6%` (`R11`) vs `98.2%` (`R8-Conflict`). `R11` still answered with the obsolete value on roughly half of both contested panels because focus replay continues to retain old values.
- **Remediation & Audit Closure (`M1` & `L1–L3` Closed -> `0/0/0/0`):**
  - **`M1`:** Discloses sidecar metadata availability asymmetry and frames `+41.146 pp` / `+39.583 pp` as combined source-contract + rule effects.
  - **`L1–L3`:** Clarifies `0/0` stale-write denominators in non-contested regimes, cites exact `R11` vs `R8-Conflict` inference wrong counts, and documents `RevisionGate` monotonic highest-revision latching (unmeasured against unsigned genuine or false verified revisions). No table cells or SHA-256 digests were altered.

## Verification & Hygiene
- **Final Cross-Family Re-Audit (`R-REAUDIT-CLAUDE-BPE-PROSE-GENERAL-CONFLICT`):** **`141 passed in 480.62s (0:08:00)`** (`0` failed, `0` skipped, **`0` Critical / `0` High / `0` Medium / `0` Low**).
- **Hygiene:** `git diff 57dd06b8134244d00d1d5f2a39918101dbfb917b..HEAD -- src/ test/` is `0` bytes; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `origin/main..HEAD` (`0` `.local` ancestor commits); `git ls-files runs` returns `0` files; clean tree, zero PII or local paths.
