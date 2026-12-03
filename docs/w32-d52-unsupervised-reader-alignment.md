# Wave 32 D#52 label-free reader alignment results

The raw-byte aligned reader recovered every retained target across the held-out grid. At 0.40 code load, four-choice recall rose from 24.35% to 59.70% for K16 and from 24.93% to 82.75% for revised keys. All four primary paired tests passed their Holm-adjusted threshold. The practical target was missed at both nonzero loads. Overall recall stayed below 90% in both primary cells and the writer admitted more than 1% of code offers.

## Design and evidence

The eight held-out seeds contributed 18,432 probe evaluations, each scored by both readers, for 36,864 predictions. The one-shot grid took 377.6 seconds with four workers on Host R WSL1 Ubuntu. Each seed shared one fit of the Wave 31 sparse-overwrite architecture trained under the Wave 32 uniform-loss objective. Both readers used the same 42,646 trained parameters and the same causal bank trace, for 0.0% parameter spread. [Preregistration](w32-d52-unsupervised-reader-alignment-prereg.md)

The aligned reader is deterministic. It compares the current raw byte with the predecessor of each live bank value, selects the newest matching position, and puts 90% probability mass on its observed successor. An offer at index zero has no predecessor. The intervention combines key matching and direct value copying, so it identifies the effect of that combined readout in the synthetic adjacent-byte layout. The fit uses equal loss weight for every real successor. Cache terms with no matching predecessor contribute a constant and thus dilute the effective cache gradient by the proportion of matching positions. The write-budget mask uses stream length to exclude padding and never-eligible offers.

At 0.40, K16 retained 47.72% of targets and revised retained 76.95%. The aligned reader's K16 miss accuracy was 22.91%, and its revised miss accuracy was 25.14%. The retained fraction and near-chance miss accuracy account for the gap between 100% conditional recall and overall recall. The historical Wave 31 sparse run at 0.40 had 74.93% K16 and 91.34% revised retention, with 0.32% code writes and zero definition displacements. Wave 32 had 4.24% code writes and ten displacements at that load. The comparison spans different seeds and cache objectives, so it cannot isolate which loss change caused the write and retention differences. [Wave 31 report](w31-d52-unsupervised-code-distractors.md)

## Recall and bank telemetry

Recall averages the equally sized probe cells. The given-hit columns pool correct predictions and latest-value hits over seeds and spans. The statistical tests below give each seed equal weight.

| Load | Cell | Bank hit | Neural recall | Aligned recall | Neural given hit | Aligned given hit | Neural unrestricted | Aligned unrestricted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | 26.63% | 25.20% | 45.90% | 22.25% | 100.00% | 25.20% | 45.90% |
| 0.00 | K16 | 47.72% | 25.33% | 60.81% | 25.65% | 100.00% | 25.33% | 60.81% |
| 0.00 | revised | 74.61% | 25.26% | 80.92% | 24.17% | 100.00% | 25.26% | 80.92% |
| 0.00 | unrevised | 32.81% | 24.41% | 49.61% | 23.21% | 100.00% | 24.41% | 49.61% |
| 0.15 | K8 | 26.63% | 24.09% | 44.99% | 21.52% | 100.00% | 24.09% | 44.99% |
| 0.15 | K16 | 47.72% | 24.41% | 60.68% | 24.01% | 100.00% | 24.41% | 60.68% |
| 0.15 | revised | 75.85% | 25.65% | 81.38% | 25.75% | 100.00% | 25.65% | 81.38% |
| 0.15 | unrevised | 33.14% | 25.39% | 50.39% | 24.56% | 100.00% | 25.39% | 50.39% |
| 0.40 | K8 | 26.63% | 25.07% | 44.92% | 25.43% | 100.00% | 25.07% | 44.92% |
| 0.40 | K16 | 47.72% | 24.35% | 59.70% | 25.92% | 100.00% | 24.28% | 59.70% |
| 0.40 | revised | 76.95% | 24.93% | 82.75% | 24.20% | 100.00% | 24.93% | 82.75% |
| 0.40 | unrevised | 33.46% | 24.74% | 49.54% | 25.88% | 100.00% | 24.74% | 49.54% |

| Load | Code writes / offers | Rate | Definition writes / offers | Admission | Displaced by code |
| --- | --- | --- | --- | --- | --- |
| 0.00 | 0 / 0 | – | 52,598 / 71,076 | 74.00% | 0 |
| 0.15 | 4,240 / 99,535 | 4.26% | 52,587 / 71,076 | 73.99% | 4 |
| 0.40 | 8,256 / 194,589 | 4.24% | 52,575 / 71,076 | 73.97% | 10 |

| Load | K16 neural miss | K16 aligned miss | Revised neural miss | Revised aligned miss | Old retained | Neural obsolete | Aligned obsolete |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | 25.03% | 25.03% | 28.46% | 24.87% | 16.41% | 25.91% | 8.27% |
| 0.15 | 24.78% | 24.78% | 25.34% | 22.91% | 16.73% | 26.24% | 8.01% |
| 0.40 | 22.91% | 22.91% | 27.40% | 25.14% | 17.51% | 26.43% | 7.88% |

## Paired inference

Each contrast is aligned minus neural with eight seed pairs and seven degrees of freedom. Intervals are unadjusted 95% paired t intervals. Each outcome has its own 12-comparison Holm step-down family. For the conditional outcome, each seed's rate pools hits across the three spans. All 36 contrasts had complete pairs.

| Outcome | Load | Cell | Gain (pp) | Unadjusted 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Four-choice recall | 0.00 | K8 | +20.70 | [+14.19, +27.21] | 0.0001352 | 0.0009455 |
| Four-choice recall | 0.00 | K16 | +35.48 | [+22.88, +48.08] | 0.0002881 | 0.0009455 |
| Four-choice recall | 0.00 | revised | +55.66 | [+45.20, +66.13] | 4.641e-06 | 5.105e-05 |
| Four-choice recall | 0.00 | unrevised | +25.20 | [+17.44, +32.95] | 0.0001182 | 0.0009455 |
| Four-choice recall | 0.15 | K8 | +20.90 | [+14.14, +27.65] | 0.0001607 | 0.0009455 |
| Four-choice recall | 0.15 | K16 | +36.26 | [+23.75, +48.78] | 0.0002418 | 0.0009455 |
| Four-choice recall | 0.15 | revised | +55.73 | [+45.49, +65.97] | 3.974e-06 | 4.769e-05 |
| Four-choice recall | 0.15 | unrevised | +25.00 | [+16.86, +33.14] | 0.0001685 | 0.0009455 |
| Four-choice recall | 0.40 | K8 | +19.86 | [+14.12, +25.59] | 7.872e-05 | 0.0007085 |
| Four-choice recall | 0.40 | K16 | +35.35 | [+22.36, +48.34] | 0.0003554 | 0.0009455 |
| Four-choice recall | 0.40 | revised | +57.81 | [+46.68, +68.95] | 5.448e-06 | 5.448e-05 |
| Four-choice recall | 0.40 | unrevised | +24.80 | [+17.06, +32.55] | 0.0001294 | 0.0009455 |
| Unrestricted recall | 0.00 | K8 | +20.70 | [+14.19, +27.21] | 0.0001352 | 0.0009455 |
| Unrestricted recall | 0.00 | K16 | +35.48 | [+22.88, +48.08] | 0.0002881 | 0.0009455 |
| Unrestricted recall | 0.00 | revised | +55.66 | [+45.20, +66.13] | 4.641e-06 | 5.105e-05 |
| Unrestricted recall | 0.00 | unrevised | +25.20 | [+17.44, +32.95] | 0.0001182 | 0.0009455 |
| Unrestricted recall | 0.15 | K8 | +20.90 | [+14.14, +27.65] | 0.0001607 | 0.0009455 |
| Unrestricted recall | 0.15 | K16 | +36.26 | [+23.75, +48.78] | 0.0002418 | 0.0009455 |
| Unrestricted recall | 0.15 | revised | +55.73 | [+45.49, +65.97] | 3.974e-06 | 4.769e-05 |
| Unrestricted recall | 0.15 | unrevised | +25.00 | [+16.86, +33.14] | 0.0001685 | 0.0009455 |
| Unrestricted recall | 0.40 | K8 | +19.86 | [+14.12, +25.59] | 7.872e-05 | 0.0007085 |
| Unrestricted recall | 0.40 | K16 | +35.42 | [+22.40, +48.43] | 0.0003557 | 0.0009455 |
| Unrestricted recall | 0.40 | revised | +57.81 | [+46.68, +68.95] | 5.448e-06 | 5.448e-05 |
| Unrestricted recall | 0.40 | unrevised | +24.80 | [+17.06, +32.55] | 0.0001294 | 0.0009455 |
| Recall given hit | 0.00 | K8 | +77.41 | [+72.86, +81.96] | 1.532e-09 | 5.282e-09 |
| Recall given hit | 0.00 | K16 | +74.43 | [+71.20, +77.67] | 1.863e-10 | 1.594e-09 |
| Recall given hit | 0.00 | revised | +75.72 | [+73.96, +77.48] | 2.31e-12 | 2.772e-11 |
| Recall given hit | 0.00 | unrevised | +77.88 | [+74.76, +81.00] | 1.045e-10 | 1.045e-09 |
| Recall given hit | 0.15 | K8 | +78.27 | [+73.27, +83.26] | 2.721e-09 | 5.442e-09 |
| Recall given hit | 0.15 | K16 | +76.73 | [+72.53, +80.93] | 9.276e-10 | 4.638e-09 |
| Recall given hit | 0.15 | revised | +74.36 | [+71.15, +77.57] | 1.771e-10 | 1.594e-09 |
| Recall given hit | 0.15 | unrevised | +75.32 | [+68.79, +81.86] | 2.288e-08 | 2.288e-08 |
| Recall given hit | 0.40 | K8 | +74.93 | [+72.14, +77.71] | 6.304e-11 | 6.934e-10 |
| Recall given hit | 0.40 | K16 | +73.21 | [+69.72, +76.69] | 3.519e-10 | 2.111e-09 |
| Recall given hit | 0.40 | revised | +75.56 | [+72.09, +79.02] | 2.691e-10 | 1.883e-09 |
| Recall given hit | 0.40 | unrevised | +74.12 | [+69.85, +78.38] | 1.32e-09 | 5.282e-09 |

The primary decision uses the four-choice and conditional families at 0.40. All four differences were positive with adjusted p below 0.05. At 0.15 and 0.40 both cells passed the 90% pooled conditional threshold. Both cells fell short of 90% overall at each load. Code-write rates pooled over all seeds, spans, and cells exceeded 1% at both loads.

## Reproducibility

The freeze was `12e73eb0cf15c92fa360ba8c4a4040e41294f034` on `e5a3a6371fa072ce1749911d4a48530430d44adb`. It was pushed to the requested branch before the held-out lock was acquired. The pre-freeze clean suite passed 378 tests in 82.27 seconds with zero failures or skips. The hard neural reader, hard aligned reader, and relaxed training path had exactly 0.0 future-token logit delta. Both hard readers shared an unchanged causal bank trace when future tokens changed. Training tests force failure on any episode annotation read, and the evaluation test rejects annotation access before prediction and verifies identical logits and bank traces under scoring annotation changes.

The post-report run of the same clean suite passed 378 tests in 43.14 seconds with zero failures or skips. The report revision differs from the freeze by 0 bytes under `src/`, `test/`, `scripts/`, and the preregistration. Every change from the Wave 31 base is an additive Wave 32 file. The repository contains zero tracked files under `runs/`.

The runner published eight complete rows and the raw journal matched the final JSON. An external verifier recomputed the paired summaries and Holm adjustments, cross-checked denominators and parameter counts, and matched SHA-256 for each frozen Git blob against its lock and working-tree copy. Artifacts are under `/var/tmp/tmt-w32-d52-reader-align/` on Host R.

| Run artifact | SHA-256 |
| --- | --- |
| `held_out.lock` | `b7587e45c18fa1413fed80dec4d0f99479aa2e78c01a347e66d9ada5c1e94b55` |
| `held_out.rows.jsonl` | `bc3c965cb2a61e3a7a88a2e2af39f2412f8ca734c600f6ffa43d3a3a64d126eb` |
| `held_out.json` | `d18550590082e98546439ca188b491c5a051e585b11c396643ba8c136106ab88` |
| `verify.py` | `1918881526f721c0e7cc72a0c780e67f59a7cf9c3f54920a77949668cf17fb0f` |

| Frozen file | LF SHA-256 |
| --- | --- |
| `src/tmt/model/w32_reader_alignment.py` | `924fbdf97b8d00fb912ec215af8a7175de5cb9a885de89f9f8dd2fd49da25802` |
| `src/tmt/runtime/w32_reader_alignment.py` | `3ff0900788881331fc29199f4a1ba11daa1722c7e59a7d8631572a5e9e40210b` |
| `scripts/w32_reader_alignment_run.py` | `0ed23039a1b59973c19762c49a8ebb0438df5f409259b7c77947e32901106afc` |
| `test/runtime/test_w32_reader_alignment.py` | `702437b68855ee967ca1331fe3f05d7b632132b1cdcb32e74bfd2988cc0f27bc` |
| `docs/w32-d52-unsupervised-reader-alignment-prereg.md` | `9d54ea1b3b6d5372334513e880c3fb973ac65caa04c2e3085529ce220327fcd3` |
