# Wave 29 preregistration: `tmt0x3+swa` under R11 / R12 / R12b (`R-W29-R12-HYBRID-SWA-ACTIVE-UNLEARNING`)

Host R WSL1 CPU. Starts directly from `origin/mehdi/research-showcase` `f1cbe3c451c6fe4c360a415c938842ac376d75c4`. Additive only: no existing audited file (`scripts/run_w27_r12_preservation.py`, `src/tmt/model/hybrid.py`, existing `docs/*`, the Wave 22-27 `distraction_*` modules) is modified.

## Question

I#48 `tmt0x3+swa` (`W = 24`, causal) gave `+51 pp` associative recall over pure `tmt0` at matched parameters. R12/R12b (Wave 25/27) solved `10x` contested revision unlearning on `tmt0` (`57.75% -> 2.56%` obsolete) but R12b's `PreservationSleep` left a Holm-significant `5x` repeated-stale lag versus R12 (`+16.25 pp` obsolete, `-23.44 pp` revised). Does a parameter-matched `tmt0x3+swa` backbone (a) accelerate `5x` contested-revision unlearning, (b) close R12b's `5x` repeated-stale lag, (c) without re-introducing R12's `5x` unchanged-recall dip and (d) without any wrong or stale write (sidecar `<= 1 KB`)?

## Design (identical streams, budgets and schedulers; only the backbone changes)

| Factor | Levels |
| --- | --- |
| Backbone (2) | `tmt0` (1 layer, dim 96, `229,331` params); `tmt0x3+swa` (`block_stack = tmt0,tmt0,tmt0,swa`, dim `84`, `swa_window = 24`, 2 heads x 8, `228,575` params, **-0.33%**, gate `<= 2%`) |
| Gate (3) | `R11` (`RevisionSleep`, support 2); `R12` (`TrustSleep`, unlearn, `suppress_weight = 0`); `R12b` (`PreservationSleep`, `sleep_floor = 2/3`, `wake_floor = 1/1`, `kl_weight = 2.0`, wake KL, balanced queues) |
| Regime (4) | `contested-fresh`, `contested-repeated-stale`, `persistent-single`, `false-high-spoof-1pct` |
| Cadence (2) | `5x` = 4,800 and `10x` = 9,600 paid updates (one stream, snapshot at both) |
| Seeds (5) | held-out `27701, 27712, 27723, 27734, 27745` (all `> 26545`, the previous maximum; disjoint from dev `11, 22, 33`) |

`24` cells per seed, `120` cells total. Every cell uses the audited corpora, `FocusTeacher` cache, `192`-record replay pool, optimizer (`lr` constant `0.015`) and exact wake = sleep budget. Both backbones are trained from the same seed's corpus for the same `12` warm-up and `12` focus epochs (equal focus optimizer steps). Arms R11/R12/R12b are the unmodified Wave 22-27 scheduler classes; the only new code is the backbone factory, a per-backbone copy of the Wave 22 label-permutation audit (asserted equal to the audited function on `tmt0`), and the runner/report.

Validity gates the report enforces (any failure aborts the report): parameters within `2%`; exact `0.0` future-token causality delta on every trained focus checkpoint (both backbones); equal arrivals across arms and backbones; exact optimizer budgets; equal `replay_pool_bytes` across arms and backbones; `floor_violations = 0`; sidecar `max_preservation_state_bytes <= 1024`; exact `0.0` 4-cycle label-permutation invariance in all `120` cells.

## Development confirmation (seeds `11, 22, 33`, hybrid, contested regimes) — completed before freeze

All five audited candidates `(sleep_floor, kl_weight)` plus R11/R12 on `contested-fresh` and `contested-repeated-stale` at `5x` and `10x` (`runs/wave29-dev`, not committed), scored with the unmodified Wave 27 `select_preservation` (Tier 1: `0` wrong/stale writes, no genuine-write shortfall vs R12, unchanged gap to R11 `>= -2 pp` at both budgets, mean `10x` obsolete `<= 2%`).

- The audited frozen config `(2/3, 2.0)` is **Tier-1 eligible on the hybrid** (`0` wrong/stale, `0` genuine shortfall, min `5x` / `10x` unchanged gap to R11 `+1.56` / `+3.65 pp`, mean `10x` obsolete `1.30%`, mean `5x` obsolete `28.9%`).
- The selector's rank would prefer `(1/2, 3.0)` (mean `5x` obsolete `22.9%`, `10x` `0.52%`). **Decision rule fixed here, before freeze:** keep the audited `(2/3, 2.0)` for both backbones because it is Tier-1 eligible, it is the config whose `5x` lag is being tested, and re-tuning on one backbone would confound the backbone contrast. This is an honest limitation: R12b may be under-tuned for the hybrid; `(1/2, 3.0)` is an untested follow-up.
- Dev `5x` repeated-stale means (3 seeds): hybrid R12 obsolete `16.1%` vs hybrid R12b `34.9%`; `tmt0` R12 `18.2%`. The lag is visible on the hybrid at dev; this is a prediction we expect may not close.
- Throughput with 5 concurrent workers on a shared host: hybrid `~64 upd/s`, `tmt0` `~150 upd/s` (hybrid is `~2.3x` slower per update). Projected held-out wall-clock `~43` min with 6 workers (`~52` min with 5): `60` hybrid cells `x ~165 s` + `60` `tmt0` cells `x ~70 s` + `10` focus trainings (`~200 s` hybrid, `~85 s` `tmt0`). This exceeds the `20-35` min aim because of the hybrid's per-update cost; the matrix is not reduced, and the actual wall-clock will be reported. Held-out runs with `--workers 6`.

## Hypotheses and decision rules

Confirmatory family (Holm `m = 4`; exact two-sided df = 4 paired Student-t unless stated; paired by seed, `n = 5`):

- **P1** (close the lag): difference-in-differences `[(hybrid R12b - hybrid R12) - (tmt0 R12b - tmt0 R12)]` of `Obsolete-answer rate` at `contested-repeated-stale`, `5x`; support requires mean `< 0` and Holm `p < 0.05`.
- **P2**: same DiD for `Revised recall`; support requires mean `> 0` and Holm `p < 0.05`.
- **P3** (no new dip): hybrid R12b minus hybrid R11 `Unchanged recall` at `contested-repeated-stale`, `5x`; one-sided exact non-inferiority test of `H0: mean <= -2 pp`; support requires Holm `p < 0.05`.
- **P4** (acceleration): `Obsolete-answer rate`, hybrid R12 minus `tmt0` R12 at `contested-fresh`, `5x`; support requires mean `< 0` and Holm `p < 0.05`.

Hard constraint (not a test): zero wrong + stale pooled writes in every R12 and R12b cell, both backbones, and all `120` invariance audits exactly `0.0`; otherwise the result is reported as a failure irrespective of P1-P4. "Closes the lag" is claimed only if P1 and P2 are both supported **and** the hybrid R12b `5x` repeated-stale obsolete rate is reported next to the hybrid R12 rate; "no new dip" requires P3.

Exploratory (stated as such): all `384` contrasts (`6` metrics x `4` regimes x `2` budgets x `8` contrast types: hybrid-minus-`tmt0` under each gate (3); R12-minus-R11 and R12b-minus-R12 within each backbone (4); the DiD (1)). Holm-Bonferroni within each metric family, `m = 64` per family (metrics: unchanged recall, revised recall, obsolete rate, IFR, wrong + stale pooled writes, genuine pooled writes). Throughput is descriptive only. Every nominal-significant exploratory result is flagged as such; honest negatives and tradeoffs (including any hybrid regression) are reported.

## Procedure

1. This preregistration, the code, and the tests are committed in **one** freeze commit directly on `f1cbe3c` after a full `pytest -q` (all existing tests plus the new ones, `0` failed, `0` skipped) and LF SHA-256 digests of the new files.
2. `scripts/run_w29_hybrid_r12_unlearning.py held-out --freeze-commit <sha> --workers 6` runs once behind an atomic `O_EXCL` lock (`runs/held_out_w29_hybrid_r12_unlearning.lock`); the runner refuses unless `HEAD` is the freeze, its parent is `f1cbe3c`, and the tree is clean.
3. `report` prints all tables and statistics; `docs/w29-r12-hybrid-swa-active-unlearning.md` is the only file committed afterwards (`git diff <freeze>..HEAD -- src/ test/ scripts/ docs/w29-r12-hybrid-swa-active-unlearning-prereg.md` must be `0` bytes), followed by a full `pytest -q` and `git push origin feat/w29-r12-hybrid-swa-unlearning-v2`.

## Scope and limitations

Synthetic BPE prose (`192` focus prompts), one width pairing, one SWA window (`24`), CPU only, a shared host (wall-clock and `upd/s` carry load variance), `n = 5` seeds (df = 4, low power), and R12b constants inherited from `tmt0`-era dev selection (the hybrid-preferred `(1/2, 3.0)` is not run on held-out).

## Freeze-time verification

Full Host R WSL1 CPU `pytest -q`: **557 passed in 478.12s (0:07:58)** (`544` pre-existing + `13` new), `0` failed, `0` skipped, run before this commit. New-file LF SHA-256 digests are recorded in the final report (the preregistration itself cannot contain its own digest).
