> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/mlx-moe-traces-coherence-v2` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `9ded5a8d1c08b4f21d9b66df69d76b1ea47213ea` *(docs-only commit over code/test freeze `7fcaf4c510b7a9f2e769d879bf7809fec7e8ef33`; `git diff 7fcaf4c..HEAD -- src/ test/` is `0` bytes; `7fcaf4c..HEAD` lists ONLY `docs/mlx-moe-traces-coherence-v2.md`)*
> - **Cross-Family Audit Verdict:** **`PASS`** (`R-AUDIT-CLAUDE-MLX-MOE-TRACES-V2`, `claudeAgent/claude-sonnet-5-5`, **`0` Critical / `0` High / `1` Medium [pre-upstream blocker: `3` inherited `.local` ancestor commits `84cfb17`, `f9e217d`, `e50a855` must be squashed/rewritten with owner authorization before any upstream PR] / `2` Low**, **`324 passed in 269.61s (0:04:29)`** Host R WSL1 CPU; author run **`324 passed` Metal GPU + `324 passed` CPU-forced**)

# PR Title: Add vectorized `gather_mm` MoE-for-traces (`D#41`) with UTF-8 safe scoring and 128-update code-coherence evaluation (`docs/mlx-moe-traces-coherence-v2.md`)

## Summary & Apple Silicon Metal GPU Results (`D#41` + `D#49`)
- **Vectorized `mx.gather_mm` Sparse MoE Scaling (`~9x` vs v1, Below Matched Dense `tmt0`):**
  - Replaced scalar Python trace looping with compiled `mx.gather_mm` (`_expert_matmul` in `src/tmt/model/moe_trace.py`) across `tmt0`, `gdn`, and `CMS-FFN`, alongside UTF-8 replacement decoding and tokenizer `UnicodeDecodeError` regression handling (fixing v1 seed `1223` crash).
  - Completed **`108/108` held-out arm-seed pairs** (`4` variants × `[1 MoE + 8 dense matches]` = `36` arms × `3` fresh seeds `(2201, 2212, 2223)`, `0` skipped rows).
  - Lifted `B=64` TMT-style MoE throughput from v1's `12,185 tok/s` to **`105,351 tok/s`**, while honestly remaining below matched dense `tmt0` baselines (`246,899 tok/s` iso-active / `175,563 tok/s` iso-total); all `227/227` throughput contention samples detected another active matching Python process (not isolated GPU numbers).
- **Honest Negative on `128`-Update Synthetic Code Coherence:**
  - Across all held-out arms at `128` updates, **greedy exact completion and AST validity remained `0.000`**.

## Audit Findings & Pre-Upstream Condition (`0` Crit / `0` High / `1` Med / `2` Low)
- **Medium Blocker (`M1`):** `3` inherited ancestor commits (`84cfb17`, `f9e217d`, `e50a855`) carry `mehdibadawi@Mehdis-MacBook-Air.local` author/committer identity and **must be squashed/rebased onto noreply identity with owner authorization before opening any upstream PR** (`33` commits ahead of `origin/experiments`; sprint commits use noreply identity).
- **Low Notes (`L1–L2`):** (`L1`) Held-out results and all `7` artifact SHA-256 digests correspond to untracked `runs/` artifacts (reproduction requires re-running); (`L2`) doc tables and paired intervals show `B=64` MoE < dense baselines, though prose highlights contention without stating that comparison explicitly.
- **Verification & Hygiene:** **`324 passed in 269.61s (0:04:29)`** Host R WSL1 CPU (`0` failed, `0` skipped; Metal GPU & CPU-forced suites both `324 passed`), `0`-byte `src/ test/` diff vs `7fcaf4c510b7a9f2e769d879bf7809fec7e8ef33`, clean working tree, `git ls-files runs` empty, zero PII/local paths in tracked tree (`git grep` clean).
