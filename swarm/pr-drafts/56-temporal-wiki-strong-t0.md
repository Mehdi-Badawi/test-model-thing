> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/temporal-wiki-strong-t0` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/temporal-wiki-bpe-bench` `3279c83`)*
> - **Commit SHA:** `8955da19ac3fd6cb198f95a37f1b52d9e517fa68` *(freeze commit `4af70c49388743915ca7b13a92aaf3249ae9513b` strictly precedes docs-only diff `+210` in `docs/temporal-wiki-strong-t0.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0`, `claudeAgent/claude-sonnet-5-5`, **`0` blocking / `0` reservations**, `6/6` prior findings closed, **`132 passed in 189.45s (0:03:09)`** VPS CPU)

# PR Title: Benchmark strong-T0 diverse-template TemporalWiki and low-peak Streaming Hybrid vs Selective Rolling LwF

## Summary
- Establishes a strong-`T0` (`82.92%` unchanged / `83.75%` later-revised across `24` disjoint paraphrase templates; `2.629` unseen near-domain prose BPB) starting checkpoint on natural-language BPE Mini-TemporalWiki, and evaluates low-memory continual update arms across `T1 -> T2` on second-look held-out seeds `(44, 55, 66, 77, 88)`.
- **T2 Revised Acquisition & True Peak Buffer/Anchor Memory (`reservoir + live wake + anchor`):**
  - **`Selective Rolling LwF`:** **`66.25%`** T2 revised (`+22.71 pp` over `Online` `43.54%`; `0 B` replay reservoir, `211,768 B` peak during anchor refresh), while retaining unchanged T2 facts at **`15.62%`** (`<= 25%` 4-choice floor).
  - **`Streaming Hybrid`:** **`58.75%`** T2 revised (`+31.25 pp` over `Full Sleep Uniform KL` `27.50%`) at **`328,244 B`** peak (**`8.36%`** of `Full Sleep Uniform KL`'s `3,926,180 B` peak), while retaining unchanged T2 facts at **`25.00%`** (4-choice floor).
  - Both arms cleared `25%` revised recall on all `5/5` seeds at T1 & T2, and learned-prose `Δ BPB` remained positive across every arm.

## Honest Limitations & Closures Verified in `8955da1` (`6/6`: `M-a`, `M-b`, `L-a..L-d`)
1. **`M-a` (Second-Look Seed Reuse):** Explicitly labels `(44, 55, 66, 77, 88)` as second-look held-out seeds already reported at `3279c83`, and designates `(99, 110, 121, 132, 143)` as the fresh unseen held-out split (`VPS-W16-CODEX-TEMPORAL-WIKI-UNSEEN-SEEDS`).
2. **`M-b` (Stable-Fact Floor & Pareto Disclosure):** Explicitly states that `Streaming Hybrid` (`25.00%`) and `Selective Rolling LwF` (`15.62%`) sit at or below the `25%` chance floor on T2 unchanged facts (effectively forgetting stable facts), overlaps `Selective Rolling LwF` vs `Online` `mean +/- SD` on both groups, and states no Pareto frontier gain on fact accuracy.
3. **`L-a`–`L-d`:** Scopes unseen prose to near-domain topic-matched generalization; clarifies `328,244 B` (`8.36%`) excludes model weights, optimizer state, and distillation scratch; documents `0` 5-gram overlap while deferring an automated in-repo leakage test beyond freeze `4af70c4`; lists all dev-frozen constants (`UPDATE_STEPS=1800`, `STREAM_RESERVOIR_DIVISOR=20`, `WAKE_BATCH=12`, `STREAM_ANCHOR_WEIGHT=0.25`, `SELECTIVE_WEIGHT=1.0`, `SELECTIVE_GAMMA=8.0`) and completed Sonnet 5.5 audit status.

## Diff Scope & Verification
- **Post-Freeze Diff (`4af70c4..8955da1`):** Docs-only in `docs/temporal-wiki-strong-t0.md` (`+210` insertions, zero `src/` or `test/` edits).
- **Full Pytest Suite:** `132 passed in 189.45s (0:03:09)` on VPS CPU (`VPS-REAUDIT-CLAUDE-TEMPORAL-WIKI-STRONG-T0`, `0` failed, `0` skipped; all derived deltas and overlap checks independently recomputed).
- **Hygiene:** Noreply commit author; zero tracked `runs/`, zero PII, emails, `.t3`, or machine paths (`0` findings remain).
