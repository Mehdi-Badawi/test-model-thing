> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-bpe-rev-aware-r8-control` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `83d78608779934d65c4825b7ea23bae30d6aac1a` *(report over code+test freeze `d0d4a6a19c981c6bb016b82d628a02d158106839`, parent `6db8108d0136267db7bafbd0c82a18f85b38fecb`; `git diff --binary d0d4a6a19c981c6bb016b82d628a02d158106839..HEAD -- src/ test/` is `0` bytes; post-freeze adds ONLY `docs/distraction-bpe-rev-aware-r8-control.md`; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Cross-Family Audit Verdict:** **`APPROVED`** (`R-AUDIT-GROK-BPE-REV-AWARE-R8`, `cursor/grok-4.7`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`152 passed in 652.46s (0:10:52)`** standalone Host R WSL1 CPU with compiled MLX CPU env vars; rescue author run **`152 passed in 292.99s`**; `9/9` frozen LF SHA-256 digests matched; Student-t `df=4` & `162`-test Holm family verified)

# PR Title: Revision-Aware `R8` Control & Metadata Integrity Stress Test (`docs/distraction-bpe-rev-aware-r8-control.md`)

## Summary & Held-Out Results (`5` Seeds: `6201, 6212, 6223, 6234, 6245`, `5x` & `10x` = `4,800` & `9,600` Paid Updates)
- **Sidecar Screen Alone (`R8-Conflict+RevMeta` vs `R8-Conflict`) Clears Bad Writes Only:**
  - Screening `R8-Conflict` for the current verified answer eliminated all stale writes in `contested-repeated-stale` (**`314/1,760` @ `5x`** & **`645/3,520` @ `10x` -> `0`**) and all wrong writes in `persistent-single` (**`20/2,960`** & **`40/5,920` -> `0`**), while revised-fact recall remained `<= 0.31%` (`0/38` IFR contrasts Holm-significant).
- **Corroboration Rule (`R11` vs `R8-Conflict+RevMeta`) Recovers Revisions With Obsolete/Unchanged Tradeoffs:**
  - `R11` lifted revised recall by **`+12.8` to `+36.3` percentage points** across regimes and budgets (`5/10` regime-budget comparisons Holm-significant at `0.05`, paying `160/160` & `320/320` target edits in `contested-fresh`).
  - Honest tradeoffs: across the three clean regimes, `R11` still answered with the obsolete value on **`55.62%–60.62%`** of revised probes, `persistent-single` `5x` unchanged recall fell from `98.91%` to `89.22%`, and `R11` mean IFR trailed `R8-Conflict+RevMeta` in `8/10` cells (`0/38` IFR Holm-significant, smallest claimed `p = 0.19`).
- **Metadata Integrity Stress (`unsigned` & `false-high` Spoof):**
  - Stripping verification on `16` prompts (`20%` unsigned) dropped `R11` target edits to **`0/160`** (`5x`) and **`0/320`** (`10x`). Injecting a false-high `1,000,000` revision on `19` prompts dropped `R11` target edits to **`0/190`** (`5x`) and **`0/380`** (`10x`).
  - `R11-Bounded` (`max_advance=1`) matched clean `R11` (`190/190` & `380/380`, identical clean/spoof `persistent-single` metrics), explicitly caveated that it relies on genuine revisions advancing by `+1` in this fixture (`R-W25-CLAUDE-BPE-UNLEARNING-TRUST-GATE` investigates active obsolete unlearning & multi-jump quorum gates separately).

## Verification & Hygiene
- **Cross-Family Audit (`R-AUDIT-GROK-BPE-REV-AWARE-R8`):** **`APPROVED` (`0/0/0/0`)**, **`152 passed in 652.46s (0:10:52)`** on Host R WSL1 CPU; `9/9` frozen LF SHA-256 digests matched (preregistration `72434bc799b333e88200b6974c737faaf765a298f2965186cd89f0a7c5c39206`, `test/runtime/test_distraction_rev_control.py` `29baa7d9849b23de3ac557ac51cb9b9759ac445a674235c72f541b64f0ce4aab`).
- **Hygiene:** `git diff --binary d0d4a6a19c981c6bb016b82d628a02d158106839..HEAD -- src/ test/` is `0` bytes; `d0d4a6a` & `83d7860` authored/committed as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` (`0` `.local` ancestors); `git ls-files runs` is empty; clean tree, zero PII or local paths.
