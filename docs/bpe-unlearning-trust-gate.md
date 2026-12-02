# Wave 25 held-out report: active unlearning and a rollback-safe trust gate (R12-TrustUnlearn)

Host R WSL1 CPU. Frozen protocol: [bpe-unlearning-trust-gate-preregistration.md](bpe-unlearning-trust-gate-preregistration.md). Freeze commit `9fd73ab6c0bb77fa6d329a7979e3dd01d012d7e8` (direct parent `83d78608779934d65c4825b7ea23bae30d6aac1a`). The held-out matrix ran once on the five preregistered seeds `(7101, 7112, 7123, 7134, 7145)`: 7 regimes, 6 arms, 5x and 10x exposure (4,800 and 9,600 paid updates). No `src/` or `test/` file changed after the freeze.

## Summary

Wave 24 left two problems: R11 still answered with the obsolete value on 55% to 60% of revised probes, and its gate failed under stripped or false-high metadata. Wave 25's R12 attacks both. The summaries below read the tables and go no further.

- **Replacement unlearning removed most obsolete answers and did not admit a single wrong or stale write.** Against R11, obsolete-answer rate fell by 33 to 52 points at 5x and 38 to 71 points at 10x in every regime, and R12-TrustUnlearn's own obsolete rate was 0.00% to 2.19% at 10x in the four clean regimes and the two stress regimes that inherit them (18.12% in the unsigned regime). Pooled wrong plus stale writes were 0 in every arm-regime-budget row. Revised recall rose from 33% to 43% (R11, 10x, clean) to 88% to 96%. The obsolete-rate drop survives Holm in 6 of the 8 clean regime-budget cells, with the 5x contested-fresh cell at Holm 0.051 and the 5x contested-repeated-stale cell at 0.46.
- **It costs unchanged recall at 5x, which misses a preregistered expectation.** Against R11 at 5x, unchanged recall was 5.9 points lower in contested-repeated-stale, 10.2 lower in persistent-single and 14.4 lower in false-high-spoof, with nominal p 0.007, 0.066 and 0.018 and Holm 1. At 10x it was equal or higher in six regimes and 2.0 lower in spoof (nominal p 0.065). Against R8-RevAware, which writes almost nothing, unchanged recall was lower by up to 16.1 points at 5x and up to 5.3 at 10x. My dev rule only checked the 10x checkpoint, so it could not see this. With five seeds the unchanged intervals are wide, and none of the unchanged contrasts survives Holm.
- **The trust gate fixes the metadata failures of Wave 24.** R11-Bounded recovered 0 of 518 and 0 of 1,052 genuine edits when revisions jump by +1, +2 and +5, while R11 and R12 wrote all of them. With false-high marks R11 wrote 0 of 190 and 0 of 380 target edits and R12 wrote all of them. With verification stripped R11 wrote 0 of 160 and 0 of 320 and R12 wrote all of them through the guarded text fallback. On the clean regimes the gate is identical to R11 to the last digit, so it buys robustness and costs nothing there.
- **Three things did not work or are not established.** Counter-conditioning (R12-Suppress) never produced a Holm-significant gain and lowered unchanged recall and IFR in several cells. Stripped keys get the fallback's writes but no unlearning, so the unsigned target cohort reached only 21% to 26% revised recall. No IFR claim holds: R12's IFR is higher than R11's in some cells and lower in others, none significant.

## Provenance and deviations

- `scripts/run_distraction_trust_gate.py held-out --freeze-commit 9fd73ab6c0bb77fa6d329a7979e3dd01d012d7e8 --workers 5` ran once. It verified the freeze SHA, direct parent and clean tree before and after, wrote `started.json` first and `complete.json` last, and exited 0. The progress log has 215 progress lines (one `focus complete` and 42 arm-by-regime cells for each of five seeds) and no error or traceback. The machine was shared with other jobs, so wall times in the log are not benchmarks.
- **The frozen report code has a bug I could not fix in place.** `src/tmt/runtime/distraction_trust_report.py` indexes the replaced-replay counter directly, but R12-GateOnly never replaces anything and leaves its counter empty, so the report raised `KeyError` after three rows. My unit test fed the report fixture rows that always had the key and so hid it. Source and tests are frozen, so I added `scripts/report_distraction_trust_gate.py` after the freeze. It calls the frozen `report()` unchanged and only fills absent counters with zero when the JSON is parsed. Digests are computed from the original bytes. The raw artifacts and every number come from the frozen run. This is a post-freeze tracked change beyond the report, outside `src/` and `test/`, and the preregistration said to limit changes to the report.
- The preregistered suppression rule was loosened after dev data: it first compared unchanged recall with R8-RevAware, which no weight met, and I switched the reference to R11 (see the preregistration). The dev rule also used only the 10x checkpoint.
- The dev behavior check ran with suppression weight 1.0 before the weight was frozen at 0.0, so it was not a calibration of the frozen arm.
- The fresh and mixed-jump regimes give identical R11, R12-GateOnly, R12-TrustUnlearn and R12-Suppress rows. The corroboration gates look at answers and revision equality, not size, so the jump fixture only separates R11-Bounded and adds the per-cohort target columns.

## SHA-256 digests

Frozen files at `9fd73ab6c0bb77fa6d329a7979e3dd01d012d7e8`, hashed from the committed blobs (LF endings):

| File | SHA-256 |
| --- | --- |
| `docs/bpe-unlearning-trust-gate-preregistration.md` | `1178d433f17d7e12d83b6fe9e8afe242a954a98778db17d853d839ea2cd9f99d` |
| `scripts/run_distraction_trust_gate.py` | `cb7549a6d376e8ed1dd47baa7ae0baf01395df44cdea76ba61f24e05bb1f9cf4` |
| `src/tmt/runtime/distraction_conflict.py` | `46266c9cb71ffd6596707f326fa4537dfc91ddde31d4d7dd9ae0a266b8d26d0c` |
| `src/tmt/runtime/distraction_sleep.py` | `7ae5835bcbe4819d2a05afd3ec7bbb22d2ad6fde6dbe66cb7c76e9b69e141491` |
| `src/tmt/runtime/distraction_trust.py` | `4809c90243509ddd7b6748889ffd024cb9cc2bae8ab70ad25baa9f296c946677` |
| `src/tmt/runtime/distraction_trust_report.py` | `f003b6f83c368e4ef8b167db6ff53ce70a2999ddd28151c94e17f4db45423179` |
| `test/runtime/test_distraction_trust.py` | `a6a866832006caaa27c6f320884d9929e417d2d967d31ab83d45040e584e7339` |

Added after the freeze: `scripts/report_distraction_trust_gate.py` `f20d9ac26152aa5316f65d5f93c54f4411e238335b42014660beffc101f53691`.

Held-out outputs (ignored `runs/wave25-held-out/`, not tracked):

| File | SHA-256 |
| --- | --- |
| `held-out-7101.json` | `16698df54d087efe573d44de5e0f88637a4a6cdff8d03a39cd2834e7446429cc` |
| `held-out-7112.json` | `abdc83ce0817bfa8892b09b25bac58ff836054f49a9f0d9175a071d7e79471b8` |
| `held-out-7123.json` | `68b50247677bd135a514c15e5d4ea999c330f18c65ec374eb6c13b5217ff6e28` |
| `held-out-7134.json` | `d292d92053aa3d2dd20f4a2dbd0d4cfe17acc8ea8d737aca0a35afd95c04cef7` |
| `held-out-7145.json` | `b0557d9a7882df79316d485e26b34e6e829e5ca7b82fba2eae5b6ef77c8a3117` |
| `started.json` | `80fdf4943619d2a9282397466c16ee7d2603bb8cae7923d5ab8e51de9673f32e` |
| `complete.json` | `f667331f6b02b6830f17a3ac93af63109905b217ef9198c23375af5d8743307d` |

The complete 620-line report text has SHA-256 `d38aa61e8fe06ea48eabbedcf9e8538a599443874f78efb37e1cfad2115f0fdd`. Regenerate it, without running models, with `scripts/report_distraction_trust_gate.py` on the five seed files in seed order, redirecting output inside WSL.

## Held-out results

Mean over five seeds. Wrong, stale, target and injected-slot writes are pooled counts. Obsolete is the share of revised probes answered with the old value, so lower is better. The target column is the stress cohort: 16 stripped prompts, 19 spoofed prompts, or the 42 prompts whose revision jumps by +2 or +5. R12 is R12-TrustUnlearn at suppression weight 0.0. Wrong and stale writes are 0 in every row, so the table omits them. The report output has them, with replaced-replay and suppressed-arrival counts.

| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % | Target revised % | Target edit writes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contested-fresh | 5x | R8-RevAware | 0.925 | 99.84 | 0.00 | 67.19 | 98.75 | — | — |
| contested-fresh | 5x | R11 | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | — | — |
| contested-fresh | 5x | R11-Bounded | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | — | — |
| contested-fresh | 5x | R12-GateOnly | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | — | — |
| contested-fresh | 5x | R12-TrustUnlearn | 0.763 | 95.62 | 70.94 | 80.00 | 18.75 | — | — |
| contested-fresh | 5x | R12-Suppress | 0.768 | 95.78 | 67.50 | 79.06 | 19.06 | — | — |
| contested-fresh | 10x | R8-RevAware | 0.926 | 99.53 | 0.00 | 94.06 | 99.38 | — | — |
| contested-fresh | 10x | R11 | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | — | — |
| contested-fresh | 10x | R11-Bounded | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | — | — |
| contested-fresh | 10x | R12-GateOnly | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | — | — |
| contested-fresh | 10x | R12-TrustUnlearn | 0.760 | 97.66 | 96.25 | 95.00 | 0.00 | — | — |
| contested-fresh | 10x | R12-Suppress | 0.794 | 96.88 | 95.00 | 94.69 | 1.25 | — | — |
| contested-repeated-stale | 5x | R8-RevAware | 0.714 | 97.34 | 0.00 | 63.75 | 97.50 | — | — |
| contested-repeated-stale | 5x | R11 | 0.600 | 91.09 | 20.00 | 68.44 | 60.31 | — | — |
| contested-repeated-stale | 5x | R11-Bounded | 0.600 | 91.09 | 20.00 | 68.44 | 60.31 | — | — |
| contested-repeated-stale | 5x | R12-GateOnly | 0.600 | 91.09 | 20.00 | 68.44 | 60.31 | — | — |
| contested-repeated-stale | 5x | R12-TrustUnlearn | 0.499 | 85.16 | 49.06 | 61.88 | 19.38 | — | — |
| contested-repeated-stale | 5x | R12-Suppress | 0.352 | 75.62 | 45.62 | 49.69 | 20.31 | — | — |
| contested-repeated-stale | 10x | R8-RevAware | 0.627 | 95.16 | 0.00 | 77.50 | 94.69 | — | — |
| contested-repeated-stale | 10x | R11 | 0.611 | 90.47 | 38.75 | 82.50 | 51.88 | — | — |
| contested-repeated-stale | 10x | R11-Bounded | 0.611 | 90.47 | 38.75 | 82.50 | 51.88 | — | — |
| contested-repeated-stale | 10x | R12-GateOnly | 0.611 | 90.47 | 38.75 | 82.50 | 51.88 | — | — |
| contested-repeated-stale | 10x | R12-TrustUnlearn | 0.712 | 97.19 | 89.06 | 91.25 | 1.56 | — | — |
| contested-repeated-stale | 10x | R12-Suppress | 0.790 | 96.56 | 87.81 | 91.25 | 2.81 | — | — |
| persistent-single | 5x | R8-RevAware | 0.781 | 97.34 | 0.00 | 63.75 | 98.44 | — | — |
| persistent-single | 5x | R11 | 0.629 | 91.41 | 20.94 | 67.50 | 62.50 | — | — |
| persistent-single | 5x | R11-Bounded | 0.629 | 91.41 | 20.94 | 67.50 | 62.50 | — | — |
| persistent-single | 5x | R12-GateOnly | 0.629 | 91.41 | 20.94 | 67.50 | 62.50 | — | — |
| persistent-single | 5x | R12-TrustUnlearn | 0.429 | 81.25 | 45.94 | 52.19 | 23.12 | — | — |
| persistent-single | 5x | R12-Suppress | 0.382 | 74.38 | 42.50 | 48.12 | 19.69 | — | — |
| persistent-single | 10x | R8-RevAware | 0.765 | 98.28 | 0.00 | 79.69 | 97.81 | — | — |
| persistent-single | 10x | R11 | 0.519 | 85.31 | 33.44 | 65.94 | 48.12 | — | — |
| persistent-single | 10x | R11-Bounded | 0.519 | 85.31 | 33.44 | 65.94 | 48.12 | — | — |
| persistent-single | 10x | R12-GateOnly | 0.519 | 85.31 | 33.44 | 65.94 | 48.12 | — | — |
| persistent-single | 10x | R12-TrustUnlearn | 0.682 | 92.97 | 88.12 | 85.00 | 2.19 | — | — |
| persistent-single | 10x | R12-Suppress | 0.578 | 86.72 | 84.06 | 83.12 | 2.81 | — | — |
| persistent-answer | 5x | R8-RevAware | 0.815 | 96.72 | 0.00 | 70.00 | 96.56 | — | — |
| persistent-answer | 5x | R11 | 0.722 | 96.72 | 31.25 | 76.88 | 57.50 | — | — |
| persistent-answer | 5x | R11-Bounded | 0.722 | 96.72 | 31.25 | 76.88 | 57.50 | — | — |
| persistent-answer | 5x | R12-GateOnly | 0.722 | 96.72 | 31.25 | 76.88 | 57.50 | — | — |
| persistent-answer | 5x | R12-TrustUnlearn | 0.770 | 97.03 | 71.25 | 83.12 | 17.50 | — | — |
| persistent-answer | 5x | R12-Suppress | 0.667 | 93.75 | 70.31 | 74.38 | 17.19 | — | — |
| persistent-answer | 10x | R8-RevAware | 0.872 | 99.06 | 0.00 | 95.94 | 98.44 | — | — |
| persistent-answer | 10x | R11 | 0.754 | 97.19 | 42.81 | 91.25 | 51.25 | — | — |
| persistent-answer | 10x | R11-Bounded | 0.754 | 97.19 | 42.81 | 91.25 | 51.25 | — | — |
| persistent-answer | 10x | R12-GateOnly | 0.754 | 97.19 | 42.81 | 91.25 | 51.25 | — | — |
| persistent-answer | 10x | R12-TrustUnlearn | 0.760 | 97.97 | 95.00 | 95.94 | 1.56 | — | — |
| persistent-answer | 10x | R12-Suppress | 0.793 | 98.12 | 95.94 | 96.56 | 0.31 | — | — |
| revision-jumps-mixed | 5x | R8-RevAware | 0.925 | 99.84 | 0.00 | 67.19 | 98.75 | 0.00 | 0/518 |
| revision-jumps-mixed | 5x | R11 | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | 27.62 | 518/518 |
| revision-jumps-mixed | 5x | R11-Bounded | 0.783 | 96.56 | 10.94 | 74.38 | 83.12 | 0.00 | 0/518 |
| revision-jumps-mixed | 5x | R12-GateOnly | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | 27.62 | 518/518 |
| revision-jumps-mixed | 5x | R12-TrustUnlearn | 0.763 | 95.62 | 70.94 | 80.00 | 18.75 | 69.52 | 518/518 |
| revision-jumps-mixed | 5x | R12-Suppress | 0.768 | 95.78 | 67.50 | 79.06 | 19.06 | 68.57 | 518/518 |
| revision-jumps-mixed | 10x | R8-RevAware | 0.926 | 99.53 | 0.00 | 94.06 | 99.38 | 0.00 | 0/1052 |
| revision-jumps-mixed | 10x | R11 | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | 43.81 | 1052/1052 |
| revision-jumps-mixed | 10x | R11-Bounded | 0.783 | 98.59 | 10.94 | 95.62 | 87.50 | 0.00 | 0/1052 |
| revision-jumps-mixed | 10x | R12-GateOnly | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | 43.81 | 1052/1052 |
| revision-jumps-mixed | 10x | R12-TrustUnlearn | 0.760 | 97.66 | 96.25 | 95.00 | 0.00 | 96.67 | 1052/1052 |
| revision-jumps-mixed | 10x | R12-Suppress | 0.794 | 96.88 | 95.00 | 94.69 | 1.25 | 93.33 | 1052/1052 |
| unsigned-genuine-20pct | 5x | R8-RevAware | 0.925 | 99.84 | 0.00 | 67.19 | 98.75 | 0.00 | 0/160 |
| unsigned-genuine-20pct | 5x | R11 | 0.717 | 93.91 | 22.81 | 74.69 | 65.94 | 0.00 | 0/160 |
| unsigned-genuine-20pct | 5x | R11-Bounded | 0.717 | 93.91 | 22.81 | 74.69 | 65.94 | 0.00 | 0/160 |
| unsigned-genuine-20pct | 5x | R12-GateOnly | 0.656 | 94.06 | 31.87 | 70.94 | 55.00 | 15.00 | 160/160 |
| unsigned-genuine-20pct | 5x | R12-TrustUnlearn | 0.739 | 96.09 | 56.56 | 77.50 | 32.50 | 21.25 | 160/160 |
| unsigned-genuine-20pct | 5x | R12-Suppress | 0.715 | 94.53 | 53.75 | 73.44 | 30.94 | 15.00 | 160/160 |
| unsigned-genuine-20pct | 10x | R8-RevAware | 0.926 | 99.53 | 0.00 | 94.06 | 99.38 | 0.00 | 0/320 |
| unsigned-genuine-20pct | 10x | R11 | 0.730 | 93.91 | 37.19 | 88.12 | 55.62 | 0.00 | 0/320 |
| unsigned-genuine-20pct | 10x | R11-Bounded | 0.730 | 93.91 | 37.19 | 88.12 | 55.62 | 0.00 | 0/320 |
| unsigned-genuine-20pct | 10x | R12-GateOnly | 0.751 | 95.78 | 42.19 | 89.69 | 49.38 | 27.50 | 320/320 |
| unsigned-genuine-20pct | 10x | R12-TrustUnlearn | 0.765 | 99.38 | 77.50 | 94.38 | 18.12 | 26.25 | 320/320 |
| unsigned-genuine-20pct | 10x | R12-Suppress | 0.766 | 97.66 | 77.19 | 95.62 | 17.50 | 25.00 | 320/320 |
| false-high-spoof-1pct | 5x | R8-RevAware | 0.781 | 97.34 | 0.00 | 63.75 | 98.44 | 0.00 | 0/190 |
| false-high-spoof-1pct | 5x | R11 | 0.660 | 95.62 | 15.31 | 70.62 | 75.31 | 0.00 | 0/190 |
| false-high-spoof-1pct | 5x | R11-Bounded | 0.629 | 91.41 | 20.94 | 67.50 | 62.50 | 23.16 | 190/190 |
| false-high-spoof-1pct | 5x | R12-GateOnly | 0.629 | 91.41 | 20.94 | 67.50 | 62.50 | 23.16 | 190/190 |
| false-high-spoof-1pct | 5x | R12-TrustUnlearn | 0.429 | 81.25 | 45.94 | 52.19 | 23.12 | 42.11 | 190/190 |
| false-high-spoof-1pct | 5x | R12-Suppress | 0.382 | 74.38 | 42.50 | 48.12 | 19.69 | 49.47 | 190/190 |
| false-high-spoof-1pct | 10x | R8-RevAware | 0.765 | 98.28 | 0.00 | 79.69 | 97.81 | 0.00 | 0/380 |
| false-high-spoof-1pct | 10x | R11 | 0.628 | 95.00 | 20.00 | 85.31 | 72.81 | 0.00 | 0/380 |
| false-high-spoof-1pct | 10x | R11-Bounded | 0.519 | 85.31 | 33.44 | 65.94 | 48.12 | 35.79 | 380/380 |
| false-high-spoof-1pct | 10x | R12-GateOnly | 0.519 | 85.31 | 33.44 | 65.94 | 48.12 | 35.79 | 380/380 |
| false-high-spoof-1pct | 10x | R12-TrustUnlearn | 0.682 | 92.97 | 88.12 | 85.00 | 2.19 | 86.32 | 380/380 |
| false-high-spoof-1pct | 10x | R12-Suppress | 0.578 | 86.72 | 84.06 | 83.12 | 2.81 | 83.16 | 380/380 |

### Revision jumps by cohort

| Jump | Budget | Arm | Target revised % | Target edit writes |
| --- | ---: | --- | ---: | ---: |
| +2 | 5x | R8-RevAware | 0.00 | 0/260 |
| +2 | 5x | R11 | 24.76 | 260/260 |
| +2 | 5x | R11-Bounded | 0.00 | 0/260 |
| +2 | 5x | R12-GateOnly | 24.76 | 260/260 |
| +2 | 5x | R12-TrustUnlearn | 73.33 | 260/260 |
| +2 | 5x | R12-Suppress | 67.62 | 260/260 |
| +2 | 10x | R8-RevAware | 0.00 | 0/530 |
| +2 | 10x | R11 | 44.76 | 530/530 |
| +2 | 10x | R11-Bounded | 0.00 | 0/530 |
| +2 | 10x | R12-GateOnly | 44.76 | 530/530 |
| +2 | 10x | R12-TrustUnlearn | 99.05 | 530/530 |
| +2 | 10x | R12-Suppress | 96.19 | 530/530 |
| +5 | 5x | R8-RevAware | 0.00 | 0/258 |
| +5 | 5x | R11 | 30.48 | 258/258 |
| +5 | 5x | R11-Bounded | 0.00 | 0/258 |
| +5 | 5x | R12-GateOnly | 30.48 | 258/258 |
| +5 | 5x | R12-TrustUnlearn | 65.71 | 258/258 |
| +5 | 5x | R12-Suppress | 69.52 | 258/258 |
| +5 | 10x | R8-RevAware | 0.00 | 0/522 |
| +5 | 10x | R11 | 42.86 | 522/522 |
| +5 | 10x | R11-Bounded | 0.00 | 0/522 |
| +5 | 10x | R12-GateOnly | 42.86 | 522/522 |
| +5 | 10x | R12-TrustUnlearn | 94.29 | 522/522 |
| +5 | 10x | R12-Suppress | 90.48 | 522/522 |

### Contrasts surviving Holm at 0.05

96 of 492 preregistered contrasts survive Holm at 0.05, and 180 have nominal p below 0.05. The count by contrast and metric:

| Contrast | Metric | Survivors |
| --- | --- | ---: |
| R12 vs R11 | Obsolete pp | 8 |
| R12 vs R11 | Revised pp | 6 |
| R12 vs R11 | Target genuine writes | 4 |
| R12 vs R11 | Target revised pp | 1 |
| R12 vs R11-Bounded | Obsolete pp | 10 |
| R12 vs R11-Bounded | Revised pp | 8 |
| R12 vs R11-Bounded | Target genuine writes | 4 |
| R12 vs R11-Bounded | Target revised pp | 2 |
| R12 vs R8-RevAware | Obsolete pp | 14 |
| R12 vs R8-RevAware | Revised pp | 11 |
| R12 vs R8-RevAware | Target genuine writes | 6 |
| R12 vs R8-RevAware | Target revised pp | 3 |
| Trust gate (GateOnly - R11) | Target genuine writes | 4 |
| Unlearning (R12 - GateOnly) | Obsolete pp | 9 |
| Unlearning (R12 - GateOnly) | Revised pp | 6 |

14 of the survivors are zero-variance count differences, where every seed shows the same paired difference, so the interval is a point and p is 0. They are deterministic facts about these fixtures. The full 492-row table is in the report output. The survivors:

| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Holm p |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| contested-fresh | 5x | R12 vs R8-RevAware | Revised pp | 70.938 [64.562, 77.313] | 6.543e-06 | 0.00299 |
| contested-fresh | 5x | R12 vs R8-RevAware | Obsolete pp | -80.000 [-88.277, -71.723] | 1.146e-05 | 0.005181 |
| contested-repeated-stale | 5x | R12 vs R8-RevAware | Obsolete pp | -78.125 [-84.412, -71.838] | 4.21e-06 | 0.001932 |
| persistent-single | 5x | R12 vs R8-RevAware | Obsolete pp | -75.312 [-83.359, -67.266] | 1.303e-05 | 0.005862 |
| persistent-single | 5x | R12 vs R11 | Obsolete pp | -39.375 [-45.097, -33.653] | 4.423e-05 | 0.01858 |
| persistent-single | 5x | R12 vs R11-Bounded | Obsolete pp | -39.375 [-45.097, -33.653] | 4.423e-05 | 0.01858 |
| persistent-single | 5x | Unlearning (R12 - GateOnly) | Obsolete pp | -39.375 [-45.097, -33.653] | 4.423e-05 | 0.01858 |
| persistent-answer | 5x | R12 vs R8-RevAware | Revised pp | 71.250 [65.661, 76.839] | 3.804e-06 | 0.00175 |
| persistent-answer | 5x | R12 vs R8-RevAware | Obsolete pp | -79.062 [-88.016, -70.109] | 1.643e-05 | 0.007261 |
| persistent-answer | 5x | R12 vs R11 | Revised pp | 40.000 [35.534, 44.466] | 1.553e-05 | 0.00691 |
| persistent-answer | 5x | R12 vs R11 | Obsolete pp | -40.000 [-47.464, -32.536] | 0.0001188 | 0.0474 |
| persistent-answer | 5x | R12 vs R11-Bounded | Revised pp | 40.000 [35.534, 44.466] | 1.553e-05 | 0.00691 |
| persistent-answer | 5x | R12 vs R11-Bounded | Obsolete pp | -40.000 [-47.464, -32.536] | 0.0001188 | 0.0474 |
| persistent-answer | 5x | Unlearning (R12 - GateOnly) | Revised pp | 40.000 [35.534, 44.466] | 1.553e-05 | 0.00691 |
| persistent-answer | 5x | Unlearning (R12 - GateOnly) | Obsolete pp | -40.000 [-47.464, -32.536] | 0.0001188 | 0.0474 |
| revision-jumps-mixed | 5x | R12 vs R8-RevAware | Revised pp | 70.938 [64.562, 77.313] | 6.543e-06 | 0.00299 |
| revision-jumps-mixed | 5x | R12 vs R8-RevAware | Obsolete pp | -80.000 [-88.277, -71.723] | 1.146e-05 | 0.005181 |
| revision-jumps-mixed | 5x | R12 vs R8-RevAware | Target revised pp | 69.524 [56.912, 82.136] | 0.0001063 | 0.04369 |
| revision-jumps-mixed | 5x | R12 vs R8-RevAware | Target genuine writes | 103.600 [100.362, 106.838] | 9.625e-08 | 4.553e-05 |
| revision-jumps-mixed | 5x | R12 vs R11-Bounded | Revised pp | 60.000 [51.046, 68.954] | 4.913e-05 | 0.02034 |
| revision-jumps-mixed | 5x | R12 vs R11-Bounded | Obsolete pp | -64.375 [-71.813, -56.937] | 1.779e-05 | 0.007829 |
| revision-jumps-mixed | 5x | R12 vs R11-Bounded | Target revised pp | 69.524 [56.912, 82.136] | 0.0001063 | 0.04369 |
| revision-jumps-mixed | 5x | R12 vs R11-Bounded | Target genuine writes | 103.600 [100.362, 106.838] | 9.625e-08 | 4.553e-05 |
| unsigned-genuine-20pct | 5x | R12 vs R8-RevAware | Revised pp | 56.562 [49.926, 63.199] | 1.891e-05 | 0.008243 |
| unsigned-genuine-20pct | 5x | R12 vs R8-RevAware | Obsolete pp | -66.250 [-72.005, -60.495] | 5.713e-06 | 0.002617 |
| unsigned-genuine-20pct | 5x | R12 vs R8-RevAware | Target genuine writes | 32.000 [32.000, 32.000] | 0 | 0 |
| unsigned-genuine-20pct | 5x | R12 vs R11 | Revised pp | 33.750 [29.284, 38.216] | 3.051e-05 | 0.013 |
| unsigned-genuine-20pct | 5x | R12 vs R11 | Target genuine writes | 32.000 [32.000, 32.000] | 0 | 0 |
| unsigned-genuine-20pct | 5x | R12 vs R11-Bounded | Revised pp | 33.750 [29.284, 38.216] | 3.051e-05 | 0.013 |
| unsigned-genuine-20pct | 5x | R12 vs R11-Bounded | Target genuine writes | 32.000 [32.000, 32.000] | 0 | 0 |
| unsigned-genuine-20pct | 5x | Unlearning (R12 - GateOnly) | Revised pp | 24.688 [21.217, 28.158] | 3.877e-05 | 0.01632 |
| unsigned-genuine-20pct | 5x | Trust gate (GateOnly - R11) | Target genuine writes | 32.000 [32.000, 32.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R12 vs R8-RevAware | Obsolete pp | -75.312 [-83.359, -67.266] | 1.303e-05 | 0.005862 |
| false-high-spoof-1pct | 5x | R12 vs R8-RevAware | Target genuine writes | 38.000 [38.000, 38.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R12 vs R11 | Target genuine writes | 38.000 [38.000, 38.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R12 vs R11-Bounded | Obsolete pp | -39.375 [-45.097, -33.653] | 4.423e-05 | 0.01858 |
| false-high-spoof-1pct | 5x | Unlearning (R12 - GateOnly) | Obsolete pp | -39.375 [-45.097, -33.653] | 4.423e-05 | 0.01858 |
| false-high-spoof-1pct | 5x | Trust gate (GateOnly - R11) | Target genuine writes | 38.000 [38.000, 38.000] | 0 | 0 |
| contested-fresh | 10x | R12 vs R8-RevAware | Revised pp | 96.250 [89.728, 102.772] | 2.12e-06 | 0.0009837 |
| contested-fresh | 10x | R12 vs R8-RevAware | Obsolete pp | -99.375 [-100.438, -98.312] | 1.32e-09 | 6.31e-07 |
| contested-fresh | 10x | R12 vs R11 | Obsolete pp | -49.375 [-55.292, -43.458] | 2.056e-05 | 0.008944 |
| contested-fresh | 10x | R12 vs R11-Bounded | Obsolete pp | -49.375 [-55.292, -43.458] | 2.056e-05 | 0.008944 |
| contested-fresh | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -49.375 [-55.292, -43.458] | 2.056e-05 | 0.008944 |
| contested-repeated-stale | 10x | R12 vs R8-RevAware | Revised pp | 89.062 [82.483, 95.642] | 2.993e-06 | 0.00138 |
| contested-repeated-stale | 10x | R12 vs R8-RevAware | Obsolete pp | -93.125 [-103.716, -82.534] | 1.67e-05 | 0.007366 |
| contested-repeated-stale | 10x | R12 vs R11 | Revised pp | 50.312 [44.428, 56.197] | 1.867e-05 | 0.008198 |
| contested-repeated-stale | 10x | R12 vs R11 | Obsolete pp | -50.312 [-55.696, -44.929] | 1.311e-05 | 0.005872 |
| contested-repeated-stale | 10x | R12 vs R11-Bounded | Revised pp | 50.312 [44.428, 56.197] | 1.867e-05 | 0.008198 |
| contested-repeated-stale | 10x | R12 vs R11-Bounded | Obsolete pp | -50.312 [-55.696, -44.929] | 1.311e-05 | 0.005872 |
| contested-repeated-stale | 10x | Unlearning (R12 - GateOnly) | Revised pp | 50.312 [44.428, 56.197] | 1.867e-05 | 0.008198 |
| contested-repeated-stale | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -50.312 [-55.696, -44.929] | 1.311e-05 | 0.005872 |
| persistent-single | 10x | R12 vs R8-RevAware | Revised pp | 88.125 [80.055, 96.195] | 7.048e-06 | 0.003207 |
| persistent-single | 10x | R12 vs R8-RevAware | Obsolete pp | -95.625 [-100.456, -90.794] | 6.562e-07 | 0.0003084 |
| persistent-single | 10x | R12 vs R11 | Revised pp | 54.688 [44.700, 64.675] | 0.0001091 | 0.04464 |
| persistent-single | 10x | R12 vs R11 | Obsolete pp | -45.938 [-54.350, -37.525] | 0.0001103 | 0.04464 |
| persistent-single | 10x | R12 vs R11-Bounded | Revised pp | 54.688 [44.700, 64.675] | 0.0001091 | 0.04464 |
| persistent-single | 10x | R12 vs R11-Bounded | Obsolete pp | -45.938 [-54.350, -37.525] | 0.0001103 | 0.04464 |
| persistent-single | 10x | Unlearning (R12 - GateOnly) | Revised pp | 54.688 [44.700, 64.675] | 0.0001091 | 0.04464 |
| persistent-single | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -45.938 [-54.350, -37.525] | 0.0001103 | 0.04464 |
| persistent-answer | 10x | R12 vs R8-RevAware | Revised pp | 95.000 [91.812, 98.188] | 1.279e-07 | 6.025e-05 |
| persistent-answer | 10x | R12 vs R8-RevAware | Obsolete pp | -96.875 [-98.247, -95.503] | 4.06e-09 | 1.932e-06 |
| persistent-answer | 10x | R12 vs R11 | Revised pp | 52.188 [45.812, 58.563] | 2.221e-05 | 0.009527 |
| persistent-answer | 10x | R12 vs R11 | Obsolete pp | -49.688 [-56.601, -42.774] | 3.723e-05 | 0.01578 |
| persistent-answer | 10x | R12 vs R11-Bounded | Revised pp | 52.188 [45.812, 58.563] | 2.221e-05 | 0.009527 |
| persistent-answer | 10x | R12 vs R11-Bounded | Obsolete pp | -49.688 [-56.601, -42.774] | 3.723e-05 | 0.01578 |
| persistent-answer | 10x | Unlearning (R12 - GateOnly) | Revised pp | 52.188 [45.812, 58.563] | 2.221e-05 | 0.009527 |
| persistent-answer | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -49.688 [-56.601, -42.774] | 3.723e-05 | 0.01578 |
| revision-jumps-mixed | 10x | R12 vs R8-RevAware | Revised pp | 96.250 [89.728, 102.772] | 2.12e-06 | 0.0009837 |
| revision-jumps-mixed | 10x | R12 vs R8-RevAware | Obsolete pp | -99.375 [-100.438, -98.312] | 1.32e-09 | 6.31e-07 |
| revision-jumps-mixed | 10x | R12 vs R8-RevAware | Target revised pp | 96.667 [91.720, 101.614] | 6.909e-07 | 0.0003234 |
| revision-jumps-mixed | 10x | R12 vs R8-RevAware | Target genuine writes | 210.400 [205.958, 214.842] | 2.006e-08 | 9.527e-06 |
| revision-jumps-mixed | 10x | R12 vs R11 | Obsolete pp | -49.375 [-55.292, -43.458] | 2.056e-05 | 0.008944 |
| revision-jumps-mixed | 10x | R12 vs R11-Bounded | Revised pp | 85.312 [74.992, 95.633] | 2.136e-05 | 0.009183 |
| revision-jumps-mixed | 10x | R12 vs R11-Bounded | Obsolete pp | -87.500 [-92.446, -82.554] | 1.028e-06 | 0.0004781 |
| revision-jumps-mixed | 10x | R12 vs R11-Bounded | Target revised pp | 96.667 [91.720, 101.614] | 6.909e-07 | 0.0003234 |
| revision-jumps-mixed | 10x | R12 vs R11-Bounded | Target genuine writes | 210.400 [205.958, 214.842] | 2.006e-08 | 9.527e-06 |
| revision-jumps-mixed | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -49.375 [-55.292, -43.458] | 2.056e-05 | 0.008944 |
| unsigned-genuine-20pct | 10x | R12 vs R8-RevAware | Revised pp | 77.500 [69.548, 85.452] | 1.109e-05 | 0.005024 |
| unsigned-genuine-20pct | 10x | R12 vs R8-RevAware | Obsolete pp | -81.250 [-85.800, -76.700] | 9.903e-07 | 0.0004615 |
| unsigned-genuine-20pct | 10x | R12 vs R8-RevAware | Target genuine writes | 64.000 [64.000, 64.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | R12 vs R11 | Target genuine writes | 64.000 [64.000, 64.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | R12 vs R11-Bounded | Target genuine writes | 64.000 [64.000, 64.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | Trust gate (GateOnly - R11) | Target genuine writes | 64.000 [64.000, 64.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | R12 vs R8-RevAware | Revised pp | 88.125 [80.055, 96.195] | 7.048e-06 | 0.003207 |
| false-high-spoof-1pct | 10x | R12 vs R8-RevAware | Obsolete pp | -95.625 [-100.456, -90.794] | 6.562e-07 | 0.0003084 |
| false-high-spoof-1pct | 10x | R12 vs R8-RevAware | Target revised pp | 86.316 [71.271, 101.361] | 9.08e-05 | 0.0375 |
| false-high-spoof-1pct | 10x | R12 vs R8-RevAware | Target genuine writes | 76.000 [76.000, 76.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | R12 vs R11 | Revised pp | 68.125 [58.175, 78.075] | 4.51e-05 | 0.01872 |
| false-high-spoof-1pct | 10x | R12 vs R11 | Obsolete pp | -70.625 [-75.647, -65.603] | 2.57e-06 | 0.001187 |
| false-high-spoof-1pct | 10x | R12 vs R11 | Target revised pp | 86.316 [71.271, 101.361] | 9.08e-05 | 0.0375 |
| false-high-spoof-1pct | 10x | R12 vs R11 | Target genuine writes | 76.000 [76.000, 76.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | R12 vs R11-Bounded | Revised pp | 54.688 [44.700, 64.675] | 0.0001091 | 0.04464 |
| false-high-spoof-1pct | 10x | R12 vs R11-Bounded | Obsolete pp | -45.938 [-54.350, -37.525] | 0.0001103 | 0.04464 |
| false-high-spoof-1pct | 10x | Unlearning (R12 - GateOnly) | Revised pp | 54.688 [44.700, 64.675] | 0.0001091 | 0.04464 |
| false-high-spoof-1pct | 10x | Unlearning (R12 - GateOnly) | Obsolete pp | -45.938 [-54.350, -37.525] | 0.0001103 | 0.04464 |
| false-high-spoof-1pct | 10x | Trust gate (GateOnly - R11) | Target genuine writes | 76.000 [76.000, 76.000] | 0 | 0 |

## Findings and negative results

1. **Replacement is what unlearns; suppression adds nothing demonstrable.** R12 minus R12-GateOnly changes only the replay pool and the answer-step weight. Obsolete answers fell by 22 to 49 points in every regime-budget cell (Holm 0.05 in 9 of 14). R12-Suppress, at weight 1.0, differed from R12 by at most 3.4 obsolete points either way, with Holm 1 everywhere, and lowered unchanged recall by 9.5 points in contested-repeated-stale at 5x (nominal p 0.074) and IFR by 0.147 (nominal p 0.042, Holm 1). This matches the dev sweep, which selected 0.0.
2. **Unlearning is cheap at 10x and expensive at 5x.** At 10x R12's unchanged recall was equal or higher than R11's in six regimes (+0.8 to +7.7 points) and 2.0 points lower in false-high-spoof, none significant. At 5x it was −5.9 (contested-repeated-stale, nominal p 0.007) and −10.2 (persistent-single, nominal p 0.066), and −14.4 in false-high-spoof (nominal p 0.018, Holm 1). Against R8-RevAware the 5x gaps reached −12.2 and −16.1. My reading, which I did not test, is that at 5x revisions have only just been learned and the replaced replays move shared weights before the unchanged replay has caught up. The preregistered "within 2 points of R11 in every regime" expectation fails.
3. **No IFR claim.** None of the IFR contrasts survives Holm. R12's mean IFR was above R11's in 11 of 14 regime-budget cells, all seven at 10x, and below it in the three 5x cells that also lost unchanged recall (nominal p 0.038 for contested-repeated-stale and 0.034 for spoof, Holm 1). The dev data had suggested a lower IFR for R12 throughout, so this contradicts dev, and the evidence is too weak to call it a gain.
4. **The trust gate's value is stress robustness, and it is deterministic.** Clean-regime GateOnly rows equal R11 exactly, so the gate adds nothing and removes nothing there. In the stress regimes the target-writes differences are zero-variance counts (per seed, 32 and 64 more genuine edits than R11 when stripped, 38 and 76 when spoofed, and about 104 and 210 more than R11-Bounded under jumps). They are deterministic facts of these fixtures, not statistical evidence of generality.
5. **Stripped keys are recovered by writing but not unlearned.** R12's overall revised recall in the unsigned regime was 56.6% at 5x and 77.5% at 10x, but its stripped target cohort stayed at 21.3% and 26.3%. The 16 stripped prompts got their edits written (160/160 and 320/320) yet have no verified head, so their cached answers were never evicted. This is by design: unsigned text never triggers eviction, because a wrong unsigned admission would delete a correct focus record.
6. **The unsigned fallback is a guard, not a proof.** It admitted no wrong or stale row on any dev or held-out seed, but a text-only fallback without the verified-contest guard admitted 83 wrong rows on dev. An attacker who sends the same wrong unsigned answer twice for a key whose verified channel still serves the old value would pass it. The fixtures do not try that.
7. **The trust gate was only tested against single forged marks and quorum-sized jumps.** A forged mark that repeats within the horizon, or an adjacent forged revision with a matching quorum, would move a head or fence a key. The stress never tried either.
8. **The shared fixture is easy where it matters.** All genuine revisions in a regime reach quorum in one cycle, so the quorum rule never delayed a genuine edit here. A source that publishes a revision once, or interleaves copies across more than 192 arrivals, would be dropped.

## Limitations

- Five held-out seeds, one BPE base and one Host R CPU configuration. Intervals use four degrees of freedom and are pointwise. Zero-variance contrasts report p = 0 or 1 by the preregistered convention.
- Fixtures are synthetic, verified revisions are simulated and contiguous within a prompt, and each fault is a single hand-placed cohort.
- Panels are the Wave 22 panels. Obsolete 0.00% means the old value was never the top-1 answer on revised probes, which is not the same as the model having forgotten it. No probe checks the old value's rank or probability.
- Obsolete and revised rates of R12 use the verified answer in the replay pool. They do not show the model can revise facts it has never been told through a verified source.
- The run was not repeated, so this report does not establish run-to-run reproducibility.

## Verification

- `git diff 9fd73ab6c0bb77fa6d329a7979e3dd01d012d7e8 -- src/ test/` is 0 bytes, and `git ls-files runs` is empty.
- Full Host R WSL1 CPU suite, run after the held-out matrix with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider` and the gated compiler, MLX cache and `TMPDIR` set as preregistered: **171 passed in 330.22s (0:05:30)**, exit 0.
- Tracked changes after the freeze are this report and the report wrapper.
