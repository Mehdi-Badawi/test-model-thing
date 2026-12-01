> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/cl-regularization-baselines` *(local approved branch; push to fork before opening PR)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `1d9cf7669a75ac4d7d8e5bf8757a0497c6254309` *(remediated from `e6492d7`)*
> - **Cross-Family Audit Verdict:** **APPROVE** (`claudeAgent/claude-sonnet-5-5`, 0 Critical / 0 High / 1 Medium minor doc note / 3 Low)

# PR Title: Add Online EWC and buffer-free LwF continual-learning regularization baselines

## Summary
- Adds Online EWC (diagonal Fisher) and buffer-free LwF regularization baselines (`src/tmt/runtime/regularization.py`, `src/tmt/runtime/regularization_benchmark.py`) across both the shift matrix (`tmt0`, `tmt1`) and scoped-overlap benchmarks, documenting `--loss {ceonly,tmt0}` CLI behavior in `src/tmt/commands.md`, `swarm/REGULARIZATION-BASELINES.md`, and `swarm/WAVE3-MATRIX.md`.
- Adds the high-`λ` EWC sweep (`λ = 10,000 / 30,000 / 100,000`) plus empirical diagonal Fisher distribution statistics (matrix medians `2.37e-12..2.20e-11`, scoped medians `5.93e-16..2.36e-14`), clearly scoping why `λ <= 100` had negligible penalty scale (`95th percentile λ*F_ii = 3.58e-3` matrix / `6.52e-9` scoped) while high `λ` increases unchanged retention alongside plasticity/BPB tradeoffs.

## Diff Scope vs `experiments`
- Stacked diff touching 27 files across `src/tmt/runtime/`, `src/tmt/commands.md`, `swarm/REGULARIZATION-BASELINES.md`, `swarm/WAVE3-MATRIX.md`, `README.md`, and `test/` modules (note: relies on stacked Wave 3 continual-learning matrix infrastructure). `LICENSE.md` untouched (MIT). Zero PII, local paths, or artifacts committed.

## Verification
- **Full Pytest Suite:** `162 passed in 151.89s` (independent CPU audit).
- **Hygiene Scan:** `0` non-portable host/path/email matches across all 27 changed files; `LICENSE.md` identical to `origin/experiments`.
- **High-`λ` EWC Sweep & Deterministic Spot-Check:**
  - Unchanged recall rises on shift matrix at `λ = 10,000` (`58.3%` on `tmt0`, `50.0%` on `tmt1`) -> `λ = 100,000` (`66.7%` on `tmt0`, `83.3%` on `tmt1`, `0.321` NLL, `25.0%` obsolete reversal, forgetting Δ BPB `1.610` vs `1.029` at `λ = 100`) and on scoped overlap (`25.0% -> 45.8%`).
  - Independent deterministic Seed-11 scoped-overlap check (`python -m tmt.runtime.scoped_overlap --seeds 11`): `online` `0.250 / 1.000`, `EWC-100` `0.250 / 1.000`, `EWC-10000` `0.438 / 1.000`, `EWC-100000` `0.500 / 1.000`.

## Minor Audit Follow-ups (Non-Blocking)
- Update `src/tmt/commands.md:73` before final PR submission so the Online EWC sentence includes `λ = 10,000, 30,000, and 100,000` alongside `1, 10, and 100`, and summarize the 27-file stacked diff scope in the PR description.
