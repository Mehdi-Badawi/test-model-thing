> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/jack-distraction-benchmark` -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `5930b579e9d7caaba3b8c5a269590ef43b274a01`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claude-sonnet-5-5`, 0 Critical / 0 High, 2 Medium methodological/JSON-serialization notes, 3 Low notes)

# PR Title: Add `tmt distraction-benchmark` (`0x..10x` focus-distraction forgetting curve & importance-filtering suite)

## Summary
- Implements a standalone deterministic MLX/Python benchmark (`python -m tmt distraction-benchmark`) measuring continual learning across escalating post-focus distraction multiples (`0x`, `1x`, `2x`, `5x`, `10x`) alongside an importance-filtering ratio that penalizes memorizing irrelevant chatter.
- Evaluates five matched-budget protocols (`R0` frozen floor, `FormatControl`, `R1` online continuation, `R2` 1:1 mixed replay, and `R3` surprise-weighted online update) over disjoint evaluation probe templates (`For the final, `, `Review the archive: `) with `>= 16` unchanged salient facts and `>= 8` revised/updated facts so frozen baselines cannot sweep revised partitions.
- Measures both answer-span NLL / contrastive margins and deterministic greedy exact match, plus seen vs. unseen distraction noise perplexity.

## Diff Scope vs `experiments`
- 8 files changed (`+830/-3`) across `src/tmt/` and `test/`. `LICENSE.md` untouched (MIT). Zero `runs/` artifacts, checkpoints, or private strings committed.

## Verification
- **Full Pytest Suite:** `84 passed in 132.60s` (independent CPU audit).
- **Independent Audit Checks Verified:**
  - **Zero Leakage:** Checked across 5 seeds (`11, 22, 33, 7, 99`): zero held-out entities or probe wrappers appear in any training partition (`warmup`, `focus`, `incoming`, `neutral`, `replay`).
  - **Exact Update-Budget Parity:** `0` budget mismatches across all 25 `(arm, budget)` rows; active arms perform identical optimizer updates (`25,920` updates by `10x`); live `R3` example weighting verified (`lr` / weight path active outside `@mx.compile`).
  - **Importance-Filtering Math:** Verified identity, negative-gain clamp, `NaN`, and extreme-NLL edge cases; `obsolete_reversal_rate` guards against empty eligibility (`None`).
- **3-Seed `0x..10x` Curve Endpoints (`10x` Distraction, `seeds=[11, 22, 33]`, mean +/- sample SD, zero LLM API calls):**

| Arm | Unchanged recall (%) | Revised acquired (%) | Importance-filtering ratio | Updates/s |
|---|---:|---:|---:|---:|
| R0 (Frozen) | `84.38 +/- 11.27` | `0.00 +/- 0.00` | `1.0000 +/- 0.0000` | — |
| FormatControl | `2.08 +/- 3.61` | `0.00 +/- 0.00` | `0.1885 +/- 0.0721` | `538.63 +/- 29.20` |
| R1 (Online) | `28.13 +/- 16.24` | `100.00 +/- 0.00` | `0.0309 +/- 0.0082` | `536.59 +/- 25.02` |
| R2 (1:1 Replay) | **`100.00 +/- 0.00`** | `68.75 +/- 6.25` | `0.2456 +/- 0.0776` | `546.44 +/- 15.76` |
| R3 (Surprise-weighted online) | `20.83 +/- 17.77` | `100.00 +/- 0.00` | `0.0531 +/- 0.0359` | `498.86 +/- 13.67` |

## Transparent Notes & Pre-Open Checklist from Audit
1. *(Medium #1 — Strict JSON vs `--output` handling on NaN/Inf)* `handle_distraction_benchmark` prints via `json.dumps(..., allow_nan=False)` (which raises uncaught `ValueError` if a diverged run produces `NaN` NLL or overflow), whereas `--output` writes standard `json.dump`; write `--output` first and sanitize non-finite scalars cleanly to `null` before stdout serialization.
2. *(Medium #2 — Honest `R3` negative finding)* Raw surprise weighting (`R3`) barely separates distraction noise from updated facts and collapses similarly to naive `R1`; retain this honest negative framing rather than portraying `R3` as effective noise filtering.
3. *(Low #3–5)* Remove the environment-specific cache variable note from `commands.md`, document that `obsolete_reversal_rate` is `None` on untrained tiny smokes without eligible `0x` baselines, and drop unrelated trailing-newline diffs in `cli.py`, `commands.py`, and `handlers.py`.
