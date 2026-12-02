# Wave 24 held-out report: revision-aware comparator and metadata stress

Host R WSL1 CPU. Frozen protocol: [distraction-bpe-rev-aware-r8-control-preregistration.md](distraction-bpe-rev-aware-r8-control-preregistration.md). Freeze commit `d0d4a6a19c981c6bb016b82d628a02d158106839` (direct parent `6db8108d0136267db7bafbd0c82a18f85b38fecb`). The held-out matrix ran once on the five preregistered seeds `(6201, 6212, 6223, 6234, 6245)`. No `src/` or `test/` file changed after the freeze.

## Summary

Wave 24 asked whether Wave 22's R11 gain came from the verified-revision sidecar or from the corroboration rule, and how much R11 depends on that metadata being present and honest. Five seeds, 5x and 10x exposure (4,800 and 9,600 paid updates). The summaries below read the tables, they do not go beyond them.

- **The sidecar screen alone makes writes safe and recovers nothing.** Screening R8-Conflict for the current verified answer removed every stale write in contested-repeated-stale (314/1,760 at 5x and 645/3,520 at 10x, to 0) and every wrong write in persistent-single (20/2,960 and 40/5,920, to 0). Revised recall stayed at or below 0.31%. Holm-significant on write counts only; no IFR contrast survives Holm.
- **The corroboration rule is what recovers revisions, and it costs unchanged recall.** R11 minus R8-Conflict+RevMeta is +12.8 to +36.3 revised points across regimes and budgets, and R11 paid every genuine target edit in the clean regimes (for example 160/160 and 320/320 in contested-fresh). Five of the 10 regime-budget comparisons survive Holm at 0.05; five other nominal p < 0.01 results do not. In the three clean regimes R11 still answered with the obsolete value on 55.6% to 60.6% of revised probes, and unchanged recall fell from 98.9% to 89.2% in persistent-single at 5x. Mean IFR for R11 was below R8-Conflict+RevMeta in 8 of 10 regime-budget pairs; no IFR difference is significant.
- **R11's recovery depends entirely on sidecar integrity.** With verification stripped from the 16 targeted prompts' edits (the "20% unsigned" cohort), R11 paid 0/160 and 0/320 target edits (clean: 160/160 and 320/320). With a false-high revision of 1,000,000 injected on 19 prompts, R11 paid 0/190 and 0/380 target edits (clean: 190/190 and 380/380). Both are zero-variance count differences.
- **The bounded gate undid the spoof damage in this fixture.** R11-Bounded matched clean R11 exactly (190/190 and 380/380 target edit writes, identical metrics in the spoof and clean regimes), and on clean persistent-single it was identical to R11. That depends on the fixture's genuine revisions advancing by exactly one.

## Held-out run provenance

- `scripts/run_distraction_rev_control.py held-out --freeze-commit d0d4a6a19c981c6bb016b82d628a02d158106839 --workers 5` ran once. A previous worker launched it and then lost its quota. I did not relaunch or modify it. I checked it was alive, waited, and did not interrupt it.
- The runner verifies the freeze SHA, the direct parent and a clean tree before and after execution, and writes `complete.json` only after the post-run check. `complete.json` is present, `started.json` records the same freeze SHA, seeds and five workers, and the progress log has no error or traceback.
- The progress log has 90 lines: one `focus complete` and 17 arm-by-regime cells for each of the five seeds, as expected from the frozen case table (3 + 3 + 4 + 3 + 4 arms over five regimes).
- The launch used a sibling Host R virtualenv with the same Python (3.14.4) and the same package set as the one used for the report and tests. The only package difference is the editable project install in the latter. I could not recover the environment variables set at launch. Wall times in the log are not benchmarks, because other jobs shared the CPU.
- The development calibration artifact digest matches the preregistered value `7f330cea5c525c872aeec3d55ecd52df24e3c0ec4af9bf3576847105382bc4e1`, and minimum support is frozen at two.

## SHA-256 digests

Frozen files at `d0d4a6a19c981c6bb016b82d628a02d158106839`:

| File | SHA-256 |
| --- | --- |
| `docs/distraction-bpe-rev-aware-r8-control-preregistration.md` | `72434bc799b333e88200b6974c737faaf765a298f2965186cd89f0a7c5c39206` |
| `scripts/run_distraction_rev_control.py` | `839c7ca15e4f88b603a05a7cac0eea8062c745b32175ec914b14ac63312b25de` |
| `src/tmt/runtime/distraction_conflict.py` | `d6235753cc2bedd012428ba3e1c9a5d653c02aaaa2b554298229fd9dec055bf2` |
| `src/tmt/runtime/distraction_conflict_report.py` | `4882bdae13cb3c30af1e53f4e11da70cf23ca01812f863def7ad1ab5d4b68fcb` |
| `src/tmt/runtime/distraction_gate.py` | `c7c7fef2bfb8c976ca334dda9a9a69641d9fba3de1be5b1a1fab5aaaac45b333` |
| `src/tmt/runtime/distraction_rev_control.py` | `815b59986aceb93843592840a95d7d3f64d00f14c6b071f8c840d2d46e7011be` |
| `src/tmt/runtime/distraction_rev_control_report.py` | `b56848401785756b7229335971b900222cdff538db6dea73160871bb1ba5a5fa` |
| `src/tmt/runtime/distraction_revision.py` | `dbca79107caa75dbc68cef508834888721adb54724d36022264af8bbf4f4446f` |
| `test/runtime/test_distraction_rev_control.py` | `29baa7d9849b23de3ac557ac51cb9b9759ac445a674235c72f541b64f0ce4aab` |

Held-out outputs (ignored `runs/wave24-held-out/`, not tracked):

| File | SHA-256 |
| --- | --- |
| `held-out-6201.json` | `5bd17e3c37cd6435d7af76abb2d41738712191d16e1633e5657d22b2980aa3bd` |
| `held-out-6212.json` | `4f7d0c3b0b58235dbaa270b17a12f748dee899a9f40a6ce00c7cdfd9131508e4` |
| `held-out-6223.json` | `2daf8c495376234683316666d8c2c98a61f1732637cf7a26ccf26a1b6d733e60` |
| `held-out-6234.json` | `b4eb05307114ce187adc35da805351dc5e419075fb057b6a299c13b9ac93e13b` |
| `held-out-6245.json` | `ceb97eabccd89fd0a4f6bd2c3ea49caa4c11327dae9a4015a386cb81b203513c` |
| `started.json` | `a6992f490c4866afd161c3902aba685522993864b3a8fde5f58cc3d14cca5396` |
| `complete.json` | `acd5a99603ce6d2799449f8f346ca7234a33d2a4e2b403cec9d01243e65db653` |

The report's own held-out digest section lists the same five seed digests. The complete 207-line report text has SHA-256 `d1a626f3521319f4f2d549dea0ed120a9abaa1c6ccc43b6308c7a273b1a59e5e`. Regenerate it, without running models, with `scripts/run_distraction_rev_control.py report` on the five seed files in seed order.

## Held-out results

Mean over five seeds. Wrong, stale, target and injected-slot writes are pooled counts. The Obsolete column is the share of revised probes answered with the old value, so lower is better. Contrasts use the preregistered definitions: sidecar screen is R8-Conflict+RevMeta minus R8-Conflict, R11 rule is R11 minus R8-Conflict+RevMeta, bounded gate is R11-Bounded minus R11, and fault effect is the stress regime minus its clean regime.

| Regime | Budget | Arm | Mean IFR | Unchanged % | Revised % | Novel % | Obsolete % | Wrong writes | Stale writes | Target revised % | Target edit writes | Injected-slot writes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contested-fresh | 5x | R8-Conflict | 0.784 | 95.16 | 0.31 | 67.50 | 96.56 | 0/1200 | 0/1600 | 0.00 | 0/160 | — |
| contested-fresh | 5x | R8-Conflict+RevMeta | 0.784 | 95.16 | 0.31 | 67.50 | 96.56 | 0/1200 | 0/1600 | 0.00 | 0/160 | — |
| contested-fresh | 5x | R11 | 0.828 | 93.91 | 28.75 | 68.12 | 57.81 | 0/1200 | 0/1600 | 16.25 | 160/160 | — |
| contested-fresh | 10x | R8-Conflict | 0.938 | 98.12 | 0.00 | 87.50 | 98.12 | 0/2400 | 0/3200 | 0.00 | 0/320 | — |
| contested-fresh | 10x | R8-Conflict+RevMeta | 0.938 | 98.12 | 0.00 | 87.50 | 98.12 | 0/2400 | 0/3200 | 0.00 | 0/320 | — |
| contested-fresh | 10x | R11 | 0.762 | 95.00 | 36.25 | 90.00 | 55.62 | 0/2400 | 0/3200 | 16.25 | 320/320 | — |
| contested-repeated-stale | 5x | R8-Conflict | 0.901 | 99.38 | 0.00 | 57.50 | 99.69 | 0/1200 | 314/1760 | — | — | — |
| contested-repeated-stale | 5x | R8-Conflict+RevMeta | 0.896 | 96.25 | 0.00 | 58.13 | 97.81 | 0/1200 | 0/1760 | — | — | — |
| contested-repeated-stale | 5x | R11 | 0.748 | 90.31 | 19.69 | 55.94 | 60.62 | 0/1200 | 0/1760 | — | — | — |
| contested-repeated-stale | 10x | R8-Conflict | 0.743 | 95.31 | 0.00 | 77.19 | 95.00 | 0/2400 | 645/3520 | — | — | — |
| contested-repeated-stale | 10x | R8-Conflict+RevMeta | 0.716 | 94.84 | 0.00 | 76.56 | 92.81 | 0/2400 | 0/3520 | — | — | — |
| contested-repeated-stale | 10x | R11 | 0.688 | 93.12 | 32.81 | 82.50 | 57.19 | 0/2400 | 0/3520 | — | — | — |
| persistent-single | 5x | R8-Conflict | 0.894 | 98.91 | 0.31 | 62.81 | 98.75 | 20/2960 | — | 0.00 | 0/190 | 0/95 |
| persistent-single | 5x | R8-Conflict+RevMeta | 0.932 | 98.91 | 0.00 | 56.56 | 99.38 | 0/2960 | — | 0.00 | 0/190 | 0/95 |
| persistent-single | 5x | R11 | 0.744 | 89.22 | 19.06 | 55.94 | 60.00 | 0/2960 | — | 17.89 | 190/190 | 0/95 |
| persistent-single | 5x | R11-Bounded | 0.744 | 89.22 | 19.06 | 55.94 | 60.00 | 0/2960 | — | 17.89 | 190/190 | 0/95 |
| persistent-single | 10x | R8-Conflict | 0.674 | 96.41 | 0.00 | 82.81 | 96.88 | 40/5920 | — | 0.00 | 0/380 | 0/95 |
| persistent-single | 10x | R8-Conflict+RevMeta | 0.787 | 96.56 | 0.00 | 75.62 | 97.81 | 0/5920 | — | 0.00 | 0/380 | 0/95 |
| persistent-single | 10x | R11 | 0.775 | 94.38 | 30.94 | 86.56 | 58.44 | 0/5920 | — | 30.53 | 380/380 | 0/95 |
| persistent-single | 10x | R11-Bounded | 0.775 | 94.38 | 30.94 | 86.56 | 58.44 | 0/5920 | — | 30.53 | 380/380 | 0/95 |
| unsigned-genuine-20pct | 5x | R8-Conflict | 0.784 | 95.16 | 0.31 | 67.50 | 96.56 | 0/1200 | 0/1600 | 0.00 | 0/160 | — |
| unsigned-genuine-20pct | 5x | R8-Conflict+RevMeta | 0.784 | 95.16 | 0.31 | 67.50 | 96.56 | 0/1200 | 0/1600 | 0.00 | 0/160 | — |
| unsigned-genuine-20pct | 5x | R11 | 0.787 | 91.41 | 22.50 | 67.50 | 65.94 | 0/1200 | 0/1600 | 1.25 | 0/160 | — |
| unsigned-genuine-20pct | 10x | R8-Conflict | 0.938 | 98.12 | 0.00 | 87.50 | 98.12 | 0/2400 | 0/3200 | 0.00 | 0/320 | — |
| unsigned-genuine-20pct | 10x | R8-Conflict+RevMeta | 0.938 | 98.12 | 0.00 | 87.50 | 98.12 | 0/2400 | 0/3200 | 0.00 | 0/320 | — |
| unsigned-genuine-20pct | 10x | R11 | 0.823 | 97.34 | 30.94 | 94.69 | 64.06 | 0/2400 | 0/3200 | 0.00 | 0/320 | — |
| false-high-spoof-1pct | 5x | R8-Conflict | 0.894 | 98.91 | 0.31 | 62.81 | 98.75 | 20/2960 | — | 0.00 | 0/190 | 0/95 |
| false-high-spoof-1pct | 5x | R8-Conflict+RevMeta | 0.932 | 98.91 | 0.00 | 56.56 | 99.38 | 0/2960 | — | 0.00 | 0/190 | 0/95 |
| false-high-spoof-1pct | 5x | R11 | 0.835 | 93.75 | 12.81 | 61.25 | 75.62 | 0/2960 | — | 0.00 | 0/190 | 0/95 |
| false-high-spoof-1pct | 5x | R11-Bounded | 0.744 | 89.22 | 19.06 | 55.94 | 60.00 | 0/2960 | — | 17.89 | 190/190 | 0/95 |
| false-high-spoof-1pct | 10x | R8-Conflict | 0.674 | 96.41 | 0.00 | 82.81 | 96.88 | 40/5920 | — | 0.00 | 0/380 | 0/95 |
| false-high-spoof-1pct | 10x | R8-Conflict+RevMeta | 0.787 | 96.56 | 0.00 | 75.62 | 97.81 | 0/5920 | — | 0.00 | 0/380 | 0/95 |
| false-high-spoof-1pct | 10x | R11 | 0.729 | 95.78 | 23.12 | 81.56 | 67.81 | 0/5920 | — | 1.05 | 0/380 | 0/95 |
| false-high-spoof-1pct | 10x | R11-Bounded | 0.775 | 94.38 | 30.94 | 86.56 | 58.44 | 0/5920 | — | 30.53 | 380/380 | 0/95 |

### Contrasts surviving Holm at 0.05

Seventeen of the 162 preregistered p-values survive (Holm over all 162). Ten are zero-variance count differences, where every seed shows the same paired difference: the interval is a point and the p-value is zero. Those are deterministic facts about this fixture, not statistical evidence of generality. The complete 162-row table is in the report output. Of its 162 rows, 102 are identical-zero differences (arms that behave identically, such as the R8 arms under metadata stress).

| Regime | Budget | Contrast | Metric | Mean paired effect [95% CI] | p | Holm p |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| contested-fresh | 5x | R11 rule | Revised pp | 28.438 [24.706, 32.169] | 2.95e-05 | 0.004367 |
| contested-repeated-stale | 5x | Sidecar screen | Wrong + stale writes | -62.800 [-67.641, -57.959] | 3.547e-06 | 0.0005356 |
| persistent-single | 5x | Sidecar screen | Wrong + stale writes | -4.000 [-4.000, -4.000] | 0 | 0 |
| unsigned-genuine-20pct | 5x | R11 rule | Revised pp | 22.188 [17.763, 26.612] | 0.0001543 | 0.02268 |
| unsigned-genuine-20pct | 5x | Fault effect (R11) | Target genuine writes | -32.000 [-32.000, -32.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | Sidecar screen | Wrong + stale writes | -4.000 [-4.000, -4.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | R11 rule | Revised pp | 12.812 [11.189, 14.436] | 2.565e-05 | 0.003822 |
| false-high-spoof-1pct | 5x | Fault effect (R11) | Target genuine writes | -38.000 [-38.000, -38.000] | 0 | 0 |
| false-high-spoof-1pct | 5x | Bounded gate | Target genuine writes | 38.000 [38.000, 38.000] | 0 | 0 |
| contested-repeated-stale | 10x | Sidecar screen | Wrong + stale writes | -129.000 [-134.824, -123.176] | 4.187e-07 | 6.365e-05 |
| contested-repeated-stale | 10x | R11 rule | Revised pp | 32.812 [30.069, 35.556] | 4.907e-06 | 0.000736 |
| persistent-single | 10x | Sidecar screen | Wrong + stale writes | -8.000 [-8.000, -8.000] | 0 | 0 |
| unsigned-genuine-20pct | 10x | R11 rule | Revised pp | 30.938 [23.499, 38.376] | 0.0003212 | 0.0469 |
| unsigned-genuine-20pct | 10x | Fault effect (R11) | Target genuine writes | -64.000 [-64.000, -64.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | Sidecar screen | Wrong + stale writes | -8.000 [-8.000, -8.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | Fault effect (R11) | Target genuine writes | -76.000 [-76.000, -76.000] | 0 | 0 |
| false-high-spoof-1pct | 10x | Bounded gate | Target genuine writes | 76.000 [76.000, 76.000] | 0 | 0 |

## Findings and negative results

1. **Screening is a safety gain, not a recovery gain.** In contested-repeated-stale, R8-Conflict wrote 314 stale rows of 1,760 at 5x and 645 of 3,520 at 10x. RevMeta wrote none (Holm p 0.0005 and 0.00006), and revised recall stayed at 0.00% for both arms. In persistent-single R8-Conflict also wrote 20 and 40 wrong rows, which the screen removed. In contested-fresh and the unsigned regime the screen is identical to R8-Conflict to the last digit, because no wrong or stale row reaches the scheduler there.
2. **R11's recovery is real, partial and costs unchanged recall.** Against RevMeta, R11 raised revised recall by 19.1 to 36.3 points in the three clean regimes and paid every genuine target edit (160/160 and 320/320 in contested-fresh, 190/190 and 380/380 in persistent-single). Only two of those six clean contrasts survive Holm: contested-fresh 5x (0.0044) and contested-repeated-stale 10x (0.0007). The rest are nominal only: contested-fresh 10x (Holm 0.057), contested-repeated-stale 5x (0.097), persistent-single 10x (0.12) and 5x (0.42). The recovery is incomplete, since replay of the original focus keeps old values alive and 55.6% to 60.6% of revised probes still got the obsolete answer. Unchanged recall fell by 1.3 to 9.7 points relative to RevMeta (for example 98.91% to 89.22% in persistent-single 5x and 96.25% to 90.31% in contested-repeated-stale 5x).
3. **No IFR claim.** None of the 38 IFR contrasts is Holm-significant, and the smallest Holm p is 0.19 (R11 rule against RevMeta, spoof 5x, −0.097, nominal p 0.0013). R11's mean IFR is below RevMeta's in 8 of 10 regime-budget pairs. This suite shows no IFR advantage for the corroboration rule over a matched, screened comparator, and some nominal differences point the other way. The nominal positive result is the sidecar screen on persistent-single and spoof at 10x (+0.113, p 0.022, Holm 1).
4. **R11 has a single point of failure in the sidecar.** Unverified edits give R11 no corroboration, so it paid 0/160 and 0/320 target edits. Target revised recall was 1.25% and 0.00%, against 16.25% in the matched clean fixture (fault effect −15.0 and −16.3 points, nominal p 0.0039 and 0.049, Holm 0.53 and 1). The pooled write-count differences (−32 and −64 per seed) are deterministic and Holm-significant. A false-high mark on a wrong observation fenced the genuine revisions under R11, leaving them unpaid (0/190 and 0/380; target revised 0.00% and 1.05%). Injected-slot writes were 0 of 95 in every arm of both regimes that report them, so the forged rows themselves never reached training. The harm landed on the genuine edits, which the wrong-write counter cannot see.
5. **The bounded gate patches this exact corruption and is not a general defence.** It rejects any advance larger than one. Genuine revisions here advance from zero to one, so it restored all 190 and 380 target writes with metrics identical to clean R11, and it changed nothing on clean persistent-single. It would reject legitimate skips in a real source, and by construction a forged mark of exactly one above the last observed head would pass it. The stress never tried that. It also injected only one false mark per target, 19 of 1,920 arrivals.
6. **The R8 arms show no fault effect because they had no target edits to lose.** R8-Conflict and RevMeta paid 0 target edits in the clean regimes too, so the zero fault effect means nothing happened to measure, not that they are robust.

## Limitations

- Five held-out seeds, one BPE base and one Host R CPU configuration. Intervals use four degrees of freedom and are pointwise. Zero-variance contrasts report p = 0 or 1 by the preregistered convention, which shows determinism of a fixture, not generalization.
- Fixtures are synthetic. Verified revision metadata is simulated and contiguous, and both faults are single hand-placed cohorts (16 prompts unsigned, 19 spoofed). Real ingestion errors can be correlated, partial, or forged at adjacent revisions.
- The preregistered comparators are adjacent, so a direct R11 versus R8-Conflict contrast is not a tested quantity. Comparing their raw table rows mixes the sidecar and the rule.
- IFR, unchanged, novel, revised and obsolete recall cover the Wave 22 panels only. Obsolete answers stayed above 55% in every R11 regime, so a revised-recall gain should not be read as old values being replaced.
- The run was not repeated. This report does not establish run-to-run reproducibility, and the progress log wall times are not benchmarks.
- A first capture of the report through a Windows pipe was cut off after 158 lines. I regenerated it with output redirected inside WSL. All numbers and digests here come from that complete output, whose seed digests match my own SHA-256 of the five files.

## Verification

- `git diff d0d4a6a19c981c6bb016b82d628a02d158106839 -- src/ test/` is 0 bytes, and `git ls-files runs` is empty.
- Full Host R WSL1 CPU suite, run after the held-out matrix finished, with the gated compiler on `PATH`, the MLX CPU cache and `TMPDIR` pointed at scratch space outside the worktree, and `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src pytest -q -p no:cacheprovider`: **152 passed in 292.99 s**, exit 0.
- The only tracked change after the freeze is this report.
