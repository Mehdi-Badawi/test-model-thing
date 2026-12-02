> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/adapter-ood-margin-near-collision` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `23e0cc88434f92816bee3528a94427f1076287c8` *(strict docs-only diff in `docs/adapter-ood-margin-near-collision.md` over code/test freeze `95d9028872ccce7f503218e97a13d5697837c61f`; `0`-byte `src/` and `test/` diff after freeze)*
> - **Cross-Family Audit Verdict:** **`PASS WITH CONDITIONS`** (`R-AUDIT-CLAUDE-ADAPTER-OOD-NEAR-COLLISION`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `1` Medium [5 inherited `.local` ancestor commits requiring owner-authorized squash before upstream PR] / `3` minor Low**, **`304 passed, 19 skipped in 294.91s (0:04:54)`** Host R WSL1 CPU [author run `408.13s`]; independent recomputation of all `5,376` probe rows, exact `0.0` detach parity, fresh held-out seeds `755..810`, and both SHA-256 digests)

# PR Title: Benchmark cosine-margin OOD calibration and near-collision false activations on multi-slot adapters (`docs/adapter-ood-margin-near-collision.md`)

## Summary & Held-Out (`755–810`, `5,376` Probe Rows) Results
- **Honest Negative Calibration Tradeoff (Not a Safe OOD Gate):**
  - Calibrating cosine-margin thresholds `(1.0, -0.007993519306182861)` at `dim=256` and `(0.5, 0.4451846182346344)` at `dim=512` increased contextual paraphrase routing from **`159 -> 291/384`** (`dim=256`) and **`67 -> 342/384`** (`dim=512`), at the cost of sharp false-activation regression:
    - Near-collision false activations rose **`363 -> 1,434/1,536`** (`dim=256`) and **`47 -> 948/1,536`** (`dim=512`).
    - Near-collision AUROC went **`0.5970 -> 0.5945`** (`dim=256`) and **`0.7134 -> 0.7133`** (`dim=512`); AUPRC dropped **`0.3782 -> 0.2449`** (`256`) and **`0.4030 -> 0.3283`** (`512`); FPR@99%TPR worsened **`96.88 -> 97.46%`** (`256`) and **`82.62 -> 89.65%`** (`512`).
    - Untrained-byte controls activated **`64/96`** (`256`, AUROC `0.9701 -> 0.5928`) and **`21/96`** (`512`) vs raw `0/96`, and background activations rose **`6/96 -> 67/96`** (`256`) and **`0/96 -> 42/96`** (`512`).
- **Strict Detach Parity Verified:**
  - Across all `12` held-out runs (`5,376` probe rows), maximum detached logit delta is **exact `0.0`**; live adapters changed zero logits on `4,304` (raw) and `1,225` (calibrated) rejected rows, with `>= 2.381175` forced-active delta and `<= 1.967e-6` control residual.

## Audit Findings & Pre-Upstream Condition (`0` Crit / `0` High / `1` Med / `3` Low)
- **Medium Condition (`M1`):** `5` ancestor commits (`84cfb17`, `f9e217d`, `e50a855`, `7519f31`, `30b1762` inherited from `feat/mlx-metal-trained-ood-8night`) carry `.local` author/committer identity and **must be squashed/rebased onto noreply identity with owner authorization before opening any upstream PR** (all `31` subsequent commits including all `5` Wave 22 commits use noreply identity).
- **Low Notes (`L1–L3`):** (`L1`) Prose line 7 highlights near-collision regression while full table shows untrained-byte & background regressions; (`L2`) missing blank line before `## Setup`; (`L3`) `verify_freeze` in `finally` block could mask an earlier run exception on failure.
- **Verification & Hygiene:** Host R WSL1 CPU pytest **`304 passed, 19 skipped in 294.91s (0:04:54)`**; `wave22-dev.json` (`aae949e7...498`) & `wave22-heldout.json` (`3262873b...632`) SHA-256 digests matched; `0`-byte `src/ test/` post-freeze diff; zero tracked `runs/`; zero PII/local paths.
