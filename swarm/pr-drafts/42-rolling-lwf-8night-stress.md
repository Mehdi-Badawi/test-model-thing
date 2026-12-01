> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/rolling-lwf-8night-stress` -> **Target:** `jrz97619761/test-model-thing:experiments` *(stacked on `feat/lwf-sleep-pareto` `1371a3d`)*
> - **Commit SHA:** `9a2334a844b9027f84b159b5303a1c932b102fe1`
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 1 Medium cross-backend variance note / 0 Low)

# PR Title: Stress-test Rolling Plain LwF and Hybrid Sleep over 8 nights and conflicting fact revisions

## Summary
- Extends the 4-night `LwF-Sleep` evaluation (`1371a3d`) to an `8`-night continual stress benchmark (`N1..N8`, exact `64` slow updates/night) comparing paired `Disjoint (S1..S8)` and `Conflicting Revisions (S1/S2 -> S5/S6)` curricula across `Online`, `Rolling Plain LwF` (`0%` buf), `Origin Plain LwF`, `Dual-Anchor Plain LwF`, `Dual-Anchor 10%-Hybrid` (`6,312 B`), `Full CE Replay` (`67,328 B`), `Full Sleep Uniform KL` (`67,328 B`), and `FormatControl`.
- Demonstrates that while `Rolling Plain LwF` holds strong `Disjoint` N8 retention (`91.56%`; `92.34%` on CPU audit) and `90.00%` latest revised recall, it suffers an **N5–N6 revision-track collapse** (`65.83%` N5, `55.25%` N6, `65.71%` N8 overall with `S3/S4` unchanged recall collapsing to `32.50% / 37.50%`), while `Full CE` and `Full Sleep KL` favor obsolete answers (`61.25%`–`63.75%` obsolete at N8).

## Diff Scope vs `1371a3d`
- `7` files changed (`+871` insertions, `-41` deletions): `docs/lwf-8night-stress.md`, `src/tmt/runtime/consolidation.py`, `src/tmt/runtime/lwf_8night_stress.py`, `src/tmt/runtime/lwf_sleep_benchmark.py`, `src/tmt/runtime/regularization.py`, `src/tmt/runtime/regularization_benchmark.py`, `test/runtime/test_lwf_8night_stress.py`.
- `LICENSE.md` identical to `origin/experiments`, zero `runs/` tracked, zero PII/local paths/hostnames/emails, `git diff --check` clean.

## Verification
- **Full Pytest Suite:** `153 passed in 164.08s` (`0:02:44`, independent CPU audit).
- **Independent Audit Invariants (`5` held-out seeds `44..88`, `1,144/1,144` checks/seed `0` failed):**
  - Exact `64` slow updates/night across every arm; `0` buffer reads/adds/`wake_step` calls on `0%`-buffer arms (`Online`, `Rolling`, `Origin`, `Dual-Anchor`).
  - Wrapper isolation verified during all training phases; payload bytes verified (`0 B` prior + `26,420 B` anchor for Rolling/Origin; `52,840 B` Dual-Anchor N2..N8; `6,312 B` Dual-Hybrid prior; `67,328 B` Full CE/KL).
  - Bit-equal `N4 -> N8` CLI `--resume` parity verified on both `disjoint` and `revisions` tracks; `0` regression vs `1371a3d` on Wave 9 arms.

## Medium Audit Note (`M1`)
- **Cross-backend numeric variance on N8 cells:** On independent CPU audit across seeds `44..88`, `61/208` (`29%`) N8 cells in `docs/lwf-8night-stress.md` differed by `1–5 pp` (`Rolling` disjoint `92.34%` vs `91.56%`, revisions `65.89%` vs `65.71%`; `Dual-Anchor` rev `73.04%` vs `73.75%`; `Full Sleep KL` obsolete `63.75%` vs `61.25%`) while same-machine reruns are bitwise deterministic and the N5/N6 trough (`65.83% / 55.25%`), `Dual-Anchor` rev latest (`78.75%`), `Full CE` obsolete (`61.25%`), and every qualitative collapse/reversal finding reproduced cleanly. Add a backend/hardware note to the reproduction section before merging upstream.
