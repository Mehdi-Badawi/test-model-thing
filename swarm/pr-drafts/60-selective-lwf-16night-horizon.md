> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-16night-horizon` *(VPS local branch pending push/sync)* -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/selective-lwf-8night-revisions` `d71bcd5`)*
> - **Commit SHA:** `563047b1c05c5a18da092f9dce7620f44c2341e8` *(strict docs-only remediation in `docs/selective-lwf-16night.md` over freeze commit `2bfe831fd71f9150105364443d440455be9fc337`; zero code or test edits)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`VPS-REAUDIT-CLAUDE-16NIGHT-LWF`, `claudeAgent/claude-sonnet-5-5`, **`0` important / `0` minor findings**, **`197 passed in 648.48s (0:10:48)`** VPS CPU; prior clean audit `786.07s`; loaded-host remediation run `1554.95s`)

# PR Title: Stress-test Selective LwF over a 16-night double-revision horizon with N8->N16 resume parity

## Summary & Held-Out (`44..88`) `N16` Double-Revision Results
- Evaluates `Selective Rolling`, `Selective Dual`, `Selective Hybrid`, `Online`, `Rolling Plain LwF`, and `Full Sleep Uniform KL` across a `16`-night double-revision horizon on held-out seeds `(44..88)` (`960` rows, `64` slow updates/night, `N8->N16` resume parity verified across `12/12` runs, `0` leakage):

| `N16` Double-Revision Arm | Accuracy % `[95% CI]` | Δ vs `Online` (pp) `[95% CI]` | Δ vs `Full Sleep Uniform KL` (pp) `[95% CI]` |
|---|---:|---:|---:|
| **`Selective Rolling`** | **`89.91 [85.33, 94.49]`** | `+5.36 [-4.14, 14.85]` | **`+26.07 [20.95, 31.19]`** |
| `Selective Dual` | `89.82 [82.03, 97.62]` | `+5.27 [-5.67, 16.20]` | `+25.98 [18.14, 33.83]` |
| `Selective Hybrid` | `85.71 [76.22, 95.21]` | `+1.16 [-15.29, 17.61]` | `+21.88 [12.83, 30.92]` |
| `Online` | `84.55 [74.98, 94.13]` | `0.00 [0.00, 0.00]` | `+20.71 [7.29, 34.14]` |
| `Rolling Plain LwF` | `73.84 [65.48, 82.20]` | `-10.71 [-24.76, 3.34]` | `+10.00 [2.39, 17.61]` |
| `Full Sleep Uniform KL` | `63.84 [59.15, 68.53]` | `-20.71 [-34.14, -7.29]` | `0.00 [0.00, 0.00]` |

## Honest Limitations & Verified Audit Closures (`M1–M2`, `L1–L3`, `L6`)
1. **`M1` (Rerun Discrepancy & N8 Match):** Discloses the `41/800` baseline-cell rerun discrepancy vs published `d71bcd5` (`docs/selective-lwf-16night.md` lines `261–263`), alongside N8 rerun agreement and the N8 `Selective Hybrid` revision-overall difference (`73.93%` published vs `73.75%` rerun).
2. **`M2` (Statistical Power & Tuning Disclosure):** Explicitly states `"no statistically detectable difference vs Online at n=5"` alongside full paired intervals, and documents the tuning scope (`5` masks and `48` dev probes for the twice-revised score).
3. **`L1–L3`, `L6` (Breakdown Counts, Clean Provenance & Deferrals):** Reports `Selective Hybrid` (`41/80`) and `Rolling Plain` (`10/80`) twice-revised counts vs `Online` (`53/80`), cites the completed Sonnet 5.5 audit (`786.07s` / `648.48s` clean runs vs `1869s` on loaded host), and cleanly defers `L4/L5` (higher-power multi-seed study & environment-boundary diagnosis) to downstream `feat/selective-lwf-16night-power`.

## Diff Scope & Verification
- **Post-Freeze Diff (`2bfe831..563047b`):** Touches ONLY `docs/selective-lwf-16night.md` (zero `src/` or `test/` changes vs freeze `2bfe831`).
- **Full Pytest Suite:** `197 passed in 648.48s (0:10:48)` on VPS CPU (`VPS-REAUDIT-CLAUDE-16NIGHT-LWF`, `0` failed, `0` skipped; prior clean audit `786.07s`; remediation run `1554.95s`).
- **Hygiene:** Zero tracked `runs/` files and zero paths, usernames, or personal email strings in the doc.
