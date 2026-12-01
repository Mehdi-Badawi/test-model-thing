> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/selective-lwf-beat-online` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/selective-lwf-8night-revisions` `d71bcd5`)*
> - **Commit SHA:** `9d0bbac4fbb794f97bc88f3c965ccbcdfbbb75d1` *(pushed on `origin`; freeze commit `72429980615451ddcb3abcff3449cd0121f5b8ff` strictly precedes docs-only commit `+85/-1` in `docs/selective-lwf-beat-online.md`)*
> - **Cross-Family Audit Verdict:** **APPROVED** (`R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE`, `cursor/grok-4.7`, **`0` Critical / `0` High / `0` Medium / `0` Low** affecting results)

# PR Title: Benchmark adaptive scale-invariant conflict-masked LwF (`Gradient Budget`) vs Online over 8 nights

## Summary
- Evaluates scale-invariant adaptive conflict-masked buffer-free LwF rules tuned on `5` dev seeds `(11, 22, 33, 101, 102)` (`RULE = 'gradient-budget'` frozen at `72429980615451ddcb3abcff3449cd0121f5b8ff`) against `Online` and `Selective Rolling` on `8` disjoint held-out seeds `(44, 55, 66, 77, 88, 99, 111, 122)` (`384` test arm-nights × `64` slow updates = `24,576` slow updates, **`0` prior-buffer bytes/reads**).
- **Honest Negative Aggregate + New Disjoint/Latest Frontier:** `Gradient Budget` sets a buffer-free frontier on **`N8` Disjoint (`99.41 +/- 1.66%`)** and **`Revised Latest` (`100.00 +/- 0.00%`, `0.00 +/- 0.00%` obsolete across `128/128` probes)**, yet **missed the sprint target** of beating `Online` on `N8` Revision-Track overall (`71.32 +/- 8.23%` vs `Online` `77.57 +/- 9.62%` [`-6.25 +/- 10.21 pp`], `Selective Rolling` `74.22 +/- 6.16%` [`-2.90 +/- 9.81 pp`]), losing `-15.62 +/- 43.81 pp` on `S4` (`50.78 +/- 36.36%` vs `Online` `66.41 +/- 31.33%`) and scoring `47.66 +/- 25.65%` on `S3` (`2/8` seed wins vs `Online`, `3/8` vs `Selective Rolling`).

## Recomputed Held-Out Results (`8` Seeds `(44, 55, 66, 77, 88, 99, 111, 122)`)
| Metric (Mean +/- Sample SD) | `Gradient Budget` (`0 B` prior buf) | `Online` / `Selective Rolling` Comparison |
|---|---:|---|
| `N8` Disjoint (`/128` probes/seed) | **`99.41 +/- 1.66%`** | Buffer-free disjoint frontier |
| `N8` Revised Latest (`128/128`) | **`100.00 +/- 0.00%`** | **`0.00 +/- 0.00%` obsolete** |
| `N8` Revision-Track Overall (`/112`/seed) | `71.32 +/- 8.23%` | `-6.25 +/- 10.21 pp` vs `Online` (`77.57 +/- 9.62%`); `-2.90 +/- 9.81 pp` vs `Selective Rolling` (`74.22 +/- 6.16%`) |
| `S3` / `S4` Revised Stability | `47.66 +/- 25.65%` / `50.78 +/- 36.36%` | `-15.62 +/- 43.81 pp` on `S4` vs `Online` (`66.41 +/- 31.33%`) |

## Diff Scope vs `d71bcd5`
- `5` files added (`+523` insertions, `0` deletions):
  - `docs/selective-lwf-beat-online.md`
  - `src/tmt/runtime/adaptive_lwf.py`
  - `src/tmt/runtime/adaptive_lwf_8night.py`
  - `src/tmt/runtime/adaptive_lwf_frozen.py`
  - `test/runtime/test_adaptive_lwf_8night.py`
- Post-freeze `7242998..9d0bbac` touches ONLY `docs/selective-lwf-beat-online.md` (`+85 / -1`). Zero tracked `runs/`, zero PII/local paths/secrets.

## Verification
- **Full Pytest Suite:** `190 passed in 242.35s (0:04:02)` (Host R WSL1 CPU, synchronous replacement Grok audit `R-AUDIT-GROK-SELECTIVE-BEAT-ONLINE`, exit 0; author run `237.81s`).
- **Audit Invariants:** Confirmed strict dev/test seed disjointness (selection rejects any test seed), `0` prior-buffer accesses (`prior_buffer_bytes == 0`), exact `64` slow updates/night (`24,576` updates total), label-free `conflict_kl` isolation, exact recomputation of every mean/SD and `-56` overall / `-27` S3+S4 / `+3` revised / `-32` unchanged error split, and `60/60` control consistency with `docs/selective-lwf-8night.md`.
- **Minor Low Arithmetic Note:** Dev prose notes `8.21 pp` above `Online` vs rounded printed difference `72.86 - 64.64 = 8.22 pp` due to rounding after subtraction; all test metrics unaffected.
