> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/integrated-cl-suite-v4-selective-lwf` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `35d5500a1a29f6e33a1a25a5ff51796f57442481` *(remediation over `6edf168` and code+test freeze `61527b1a0fbdc6e1ba543683ee470064c9f56e4e`; `git diff 61527b1a0fbdc6e1ba543683ee470064c9f56e4e..HEAD -- src/ test/` is `0` bytes; `6edf168..HEAD` touches ONLY `docs/integrated-cl-suite-v4.md` and `scripts/run-cl-suite-v4.ps1` [`+69/-10`]; `0` `.local` ancestor emails across `origin/main..HEAD`)*
> - **Final Re-Audit Verdict:** **`APPROVED`** (`R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4`, `claudeAgent/claude-sonnet-5-5`, **`0` blocking**, **`269 passed in 177.90s (0:02:57)`** Host R WSL1 CPU with compiled MLX CPU env vars; PowerShell `Parser::ParseFile` `0` syntax errors; Grok remediation `35d5500` **`269 passed in 294.04s (0:04:54)`**)

# PR Title: Unified Continual-Learning Suite v4 (`docs/integrated-cl-suite-v4.md`)

## Summary & Held-Out Results (`320` Trajectories, `5` Seeds: `495, 506, 517, 528, 539`)
- **Multi-Architecture Continual Learning Matrix (`tmt0`, `tmt1`, `gdn`, `cms`):**
  - Across `320` distinct trajectories (`1,752 s` held-out batch wall time; maximum parameter gap `4.647286%`; `320/320` adapter night checks with exact **`0.0`** maximum absolute detach-logit delta):
  - **Descriptive Leaders & Contrasts:** `Decoupled EWC` led mean night-8 latest recall at `16` updates/night (**`38.50%`**), and `CE Replay` led at one shift epoch (**`35.91%`**) and two shift epochs (**`42.25%`**). All six champion contrasts vs `Online` included zero; at two shift epochs, `CE Replay` beat `Selective Rolling LwF` (`+2.94 pp`) and position-free `Salience Micro-Replay` (`+5.50 pp`).
  - **Auxiliary Memory Footprint:** Token-ID-agnostic `Salience Micro-Replay` retained **`200 B`** auxiliary state (`5.67%` of `CE Replay`'s `3,528 B` auxiliary state including `2,504 B` RNG state & bookkeeping) vs `811,308 B` `Selective Rolling LwF` (both teachers).
  - **Timing-Free Digests (SHA-256):** summary `c6957b031452abc82f800a27b9670da7f06fdcde916d7978f82ec9b003496ba6`, content `14133bf0060211e4c2df923c444a2ac72dd300822dab85735e84c1293847414f`.
- **Remediation & Audit Closure (`M1` & `L1–L4` Closed):**
  - **`M1` (`scripts/run-cl-suite-v4.ps1`):** Replaced hardcoded Host R paths with validated absolute environment/parameter inputs (`TMT_PYTHON`, `TMT_GXX_BIN`, `MLX_CPU_CACHE_DIR`, `TMT_TMPDIR`) bridged via `WSLENV` `/u` and restored cleanly in `finally` (`0` PowerShell parser errors).
  - **`L1–L4` (`docs/integrated-cl-suite-v4.md`):** Documented leave-one-out Salience scorer numerator vs `contexts[token] + 3` denominator (`L1`), exact `200 B / 3,528 B` (`5.67%`) RNG+bookkeeping ratio (`L2`), final-lane recurrent-state layout variance (`L3`), and cross-branch provenance (`fa48a20`, `a590dd7`, `1fa8e1f9`, `5057e4b` live on sibling swarm branches outside this branch's Git object graph; `L4`) without altering any metric cell or digest.

## Verification & Hygiene
- **Final Cross-Family Re-Audit (`R-REAUDIT-CLAUDE-UNIFIED-CL-SUITE-V4`):** **`269 passed in 177.90s (0:02:57)`** (`0` failed, `0` skipped, **`APPROVED`**, `0` blocking; non-blocking doc phrase note re: default WSL distribution checked at runtime).
- **Hygiene:** `git diff 61527b1a0fbdc6e1ba543683ee470064c9f56e4e..HEAD -- src/ test/` is `0` bytes; noreply identity `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>` across `origin/main..HEAD` (`0` `.local` ancestors); `git ls-files runs/` lists `0` files; clean tree, zero PII or local user paths.
