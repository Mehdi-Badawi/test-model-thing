> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-metal-maxsim-prose-router` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `799c823ef884863cbc3d89dfc31dd4c34b4aaa0f` *(remediation over `479e276654bbae8aa039ff8bec980e2e83c94642` and `src/` freeze `a97cfc4056a71937e48fd7a2245170dd05cb07bd`; `0`-byte `src/` diff after freeze; `479e276..HEAD` touches ONLY `docs/mlx-metal-maxsim-prose-router.md` [+25/−5] and `test/runtime/test_metal_maxsim_prose.py` [+25])*
> - **Final Re-Audit Verdict:** **`APPROVED`** (`R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `0` Medium / `0` Low**, **`290 passed, 24 skipped [Metal] in 342.32s (0:05:42)`** standalone Host R WSL1 CPU [`M1–M3` & `L1–L4` all closed]; remediation author run `290 passed, 24 skipped in 587.67s`; Apple Silicon Metal GPU `Device(gpu, 0)` `313 passed`; **pre-upstream note:** squash/rebase `5` inherited `.local` ancestor commits `84cfb17`, `f9e217d`, `e50a855`, `7519f31`, `30b1762` onto noreply identity with owner authorization before opening any upstream PR)

# PR Title: Add background-suppressed token-level MaxSim contrastive adapter router for multi-token BPE prose (`docs/mlx-metal-maxsim-prose-router.md`)

## Summary & Apple Silicon Metal GPU Results
- **Held-Out Paraphrase Routing Breakthrough (`0/32 -> 91/96 & 93/96`):**
  - Background-suppressed token-level MaxSim raised held-out paraphrase routing from Wave 20's `0/32` whole-prompt pooling to **`91/96` (`dim=256`)** and **`93/96` (`dim=512`)** (note: counts measure template-invariant token matching against enrolled name bags by construction; `Save` column explicitly labeled in-sample self-match at offset `0` with `28/32` seed-418 detail at `dim=256`).
- **Strict Detach Parity & Multi-Night Recall (`48/48` Exact `0.0`):**
  - Verified **`48/48` exact `0.0`** detach parity across held-out checks, and verified non-causal training-gate suppression (`test_value_digits_are_suppressed_in_training_gates` runs under `mx.cpu` as part of `290 passed`, confirming digit-only rows produce `None` slot cosines and zero gates without altering Save/Read gates).
  - Mean N8 current-value recall reached **`32.81% / 24.74% / 25.00%`** (`dim=256`) and **`35.94% / 25.26% / 25.13%`** (`dim=512`) for Adapter / Online / Selective LwF (far below the routing ceiling; no CIs or significance tests computed and compute/parameter counts differ from baselines).
- **Honest OOD & Ancestor Disclosures:**
  - Discloses **`8/48` trained-OOD** and **`12/48` untrained-OOD** false activations (`diagnose()` helper provided across thresholds `0.50–0.90`), documents that Metal `runs/` artifacts are local/untracked, and documents the owner-authorized squash needed for the `5` inherited `.local` commits prior to upstream submission.

## Verification & Hygiene
- **Host R WSL1 CPU Re-Audit (`R-REAUDIT-CLAUDE-MLX-MAXSIM-PROSE-ROUTER`):** **`290 passed, 24 skipped in 342.32s (0:05:42)`** (remediation run `587.67s`; Metal GPU `313 passed`), **`0/0/0/0`** open findings, all `12` SHA-256 digests preserved intact (`4` `src`/`test` digests matched `git show HEAD:<file>`).
- **Hygiene:** `git diff a97cfc4056a71937e48fd7a2245170dd05cb07bd..HEAD -- src/` is `0` bytes, `799c823ef884863cbc3d89dfc31dd4c34b4aaa0f` uses noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`, clean working tree, zero tracked `runs/`, zero PII or local paths.
