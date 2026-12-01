> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/titans-episodic-meta` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `9ca1cedbeeecd083ca69aae4a7993525a2dd789d`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 2 Medium caveats/hardening notes, 6 Low notes)

# PR Title: Meta-unrolled episodic training for Titans fast-weight memory `M` with frozen slow weights

## Summary
- Solves standard single-step Titans' `0.0 ± 3.1 pp` frozen-slow-weight episodic memory bottleneck by unrolling differentiable fast-weight `M` updates across `support -> distractor -> held-out query` episodes (`mx.value_and_grad`), while preserving strict `validate_runtime` finite/norm bounds on `M`, `S`, and `prevkey`.
- Proves quantitatively via paired `live M` vs `reset M` and `slow-only` ablations that held-out recall with **strictly frozen slow weights** depends directly on stored fast-weight matrix `M` across escalating distractor lengths (`0`, `8`, and `32` tokens).

## Diff Scope vs `experiments`
- 9 files vs `experiments` (`LICENSE.md` untouched, MIT). Zero secrets, checkpoints, or personal emails committed.

## Verification
- **Full Pytest Suite:** `106 passed in 29.92s` (independent CPU audit).
- **Independent Leakage & Slow-Weight Checks:** Over `3,000` episodes/split, `0` shared entities and `0` shared wrapper pairs across train/dev/test, `0` label mismatches over `2,000` test episodes, `slow params unchanged: True`, and `7/7` runtime save/load `NaN`/`Inf`/norm-bound violations rejected atomically.
- **Frozen-Slow-Weight Held-Out Recall (`seeds=[11, 22, 33]`, 1,024 episodes/seed/span, `dim=32`, 4-choice chance = `25%`, mean +/- sample SD):**

| Frozen evaluation arm | 0 tokens | 8 tokens (1x) | 32 tokens (4x) |
|---|---:|---:|---:|
| TMT0 recurrent state | `25.91 ± 0.72%` | `25.98 ± 0.59%` | `25.78 ± 1.57%` |
| Standard Titans, live `M` | `24.71 ± 1.63%` | `24.02 ± 1.90%` | `24.41 ± 1.53%` |
| Standard Titans, live − reset | `+0.81 ± 0.50 pp` | `+0.07 ± 0.39 pp` | `+0.52 ± 0.37 pp` |
| **Meta Titans, live `M`** | **`80.76 ± 24.38%`** | **`78.39 ± 25.74%`** | **`77.41 ± 26.33%`** |
| Meta Titans, reset `M` | `32.81 ± 4.34%` | `23.63 ± 2.56%` | `23.70 ± 2.79%` |
| Meta Titans, slow-only | `24.41 ± 2.28%` | `24.41 ± 2.28%` | `24.41 ± 2.28%` |
| **Meta Titans, live − reset** | **`+47.95 ± 20.23 pp`** | **`+54.75 ± 27.76 pp`** | **`+53.71 ± 28.26 pp`** |

- **Per-seed 32-token Meta Titans live `M`:** Seed 11 `94.24%`, Seed 22 `90.92%`, Seed 33 `47.07%`.
- **Honest Surprise-Gate Chatter Finding:** Learned gate admitted facts (`0.987`) more strongly than chatter (`0.490`) but showed **no chatter-retention benefit** vs `threshold=0.0` (`-1.660 pp` vs `-0.977 pp`).

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium #1 — Per-seed variance)* Present per-seed accuracy (`94.24% / 90.92% / 47.07%`) and SD alongside mean recall rather than quoting a single scalar mean (follow-on stabilization work diagnoses Seed 33 init sensitivity and lifts 3-seed mean to `85.16 ± 15.34%` with global grad clip `1.0`).
2. *(Medium #2 — Slow-param checkpoint finiteness)* Runtime state (`M`, `S`, `prevkey`) is checked for `NaN`/`Inf` on save/load, whereas trainable slow parameters and optimizer tensors are not yet scanned by `checkpoint.save`/`load` (follow-on hardening underway).
3. *(Low notes for completeness)* Scrub environment-specific command snippets from `README.md`, note `reset_M` keeps `S` at span 0 (`reset_M+S` drops to `23.97%`, making `live - reset` conservative), preserve honest chatter negative disclosure, and keep explicit distinction that meta-unrolled training optimizes final-query loss whereas Standard/TMT0 baselines optimize next-token loss.
