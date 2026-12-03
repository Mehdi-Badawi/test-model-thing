# Wave 32b D#52 retention and neural reader results

At 0.40 code load, K16 retention moved from 22.92% to 100.00% and pooled code writes fell from 3.61% to 0.00%. The learned reader reached 100.00% K16 and 97.72% revised four-choice recall. The respective W32 Neural baselines were 25.59% and 24.61%.

The two preregistered practical bank targets were met and both paired improvements passed their Holm-adjusted threshold. The four primary learned-reader gains over W32 Neural passed. Learned and Aligned tied on every seed for all four noninferiority comparisons at the 2-percentage-point margin.

## Design

Eight seeds contributed 18,432 probes and 73,728 reader predictions. The grid took 474.8 seconds on four workers on Host R WSL1 Ubuntu. Both banks hold 16 positions outside the 24-byte local window. The frozen baseline has 42,646 parameters. The learned readout uses 32,898 additional fitted parameters and the count writer fitted 1,780 to 1,793 supported contexts across seeds. W32 Aligned and Aligned apply the same copy rule to the original and new banks respectively. Learned and Aligned share the new bank and the W32 Neural fallback. [Preregistration](w32b-d52-unsupervised-retention-neural-prereg.md)

The primary outcomes measure transfer within the synthetic Wave 32 generator under two constraints identified by the cross-family audit. Held-out code distractors draw from the same closed 14-entry `CODE_SNIPPETS` pool used to fit the writer's transition counts. In the audit, eight unseen synthetic code snippets increased code writes from 0/3,441 (0.00%) to 31/3,524 (0.88%) and reduced retention in one cell to 94%. The reported 0 / 192,328 code writes applies to the closed pool. The generator uses a shared one-byte adjacent predecessor as the retrieval address across contexts. Under a non-adjacent layout (`~k=v\n`, query `?k=`), Learned and Aligned both fell to 25% four-choice chance. The one-byte adjacent predecessor is a hard requirement for these results. Wave 33 investigates non-adjacent layouts further.

Zero explicit labels reached model training or inference. The transition-count writer cutoff was selected on the development seeds using a provenance-based code/definition score audit. Those provenance labels informed hyperparameter threshold selection, as documented in the preregistration.

The reader learned its projections and decoder from unit-weight raw successors and its pointer calibration used the raw alignment teacher. The learned reader returns a normalized probability vector and the scorer uses ranks for every arm. A repeated predecessor has the same learned key embedding in the bank. Because that embedding also addresses slots, the bank result combines admission and overwrite-address changes. Learned and Aligned use the same retained probes for conditional recall. The cross-bank conditional difference against W32 Neural can also reflect the change in which probes the bank retained.

The paired W32 baseline was retrained on this run's seed cohort. The earlier Wave 32 report recorded 47.72% K16 retention at 0.40 on its own eight-seed cohort. [Wave 32 report](w32-d52-unsupervised-reader-alignment.md)

## Recall and retention

Each recall cell lists four-choice recall, recall given a latest-value hit, and unrestricted recall in that order. Conditional rates pool counts across seeds and spans. The retained counts use 1,536 probes per load and cell.

| Load | Cell | W32 retained | W32b retained | W32 Neural | W32 Aligned | Learned | Aligned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | 16.34% (251) | 100.00% (1,536) | 25.72% / 26.69% / 25.72% | 37.70% / 100.00% / 37.70% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.00 | K16 | 22.92% (352) | 100.00% (1,536) | 25.46% / 21.88% / 25.46% | 43.36% / 100.00% / 43.36% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.00 | revised | 65.36% (1,004) | 97.14% (1,492) | 24.93% / 25.00% / 24.93% | 73.63% / 100.00% / 73.63% | 97.14% / 100.00% / 97.14% | 97.14% / 100.00% / 97.14% |
| 0.00 | unrevised | 14.45% (222) | 100.00% (1,536) | 23.05% / 23.87% / 23.05% | 34.05% / 100.00% / 34.05% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.15 | K8 | 16.34% (251) | 100.00% (1,536) | 25.26% / 23.90% / 25.26% | 37.70% / 100.00% / 37.70% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.15 | K16 | 22.92% (352) | 100.00% (1,536) | 24.54% / 25.00% / 24.54% | 41.73% / 100.00% / 41.73% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.15 | revised | 65.17% (1,001) | 97.07% (1,491) | 26.50% / 26.77% / 26.50% | 74.09% / 100.00% / 74.09% | 97.07% / 100.00% / 97.07% | 97.07% / 100.00% / 97.07% |
| 0.15 | unrevised | 14.39% (221) | 100.00% (1,536) | 24.74% / 24.89% / 24.74% | 35.55% / 100.00% / 35.55% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.40 | K8 | 16.34% (251) | 100.00% (1,536) | 25.72% / 27.49% / 25.72% | 37.57% / 100.00% / 37.57% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.40 | K16 | 22.92% (352) | 100.00% (1,536) | 25.59% / 25.00% / 25.59% | 42.77% / 100.00% / 42.77% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |
| 0.40 | revised | 66.60% (1,023) | 97.72% (1,501) | 24.61% / 25.32% / 24.61% | 74.09% / 100.00% / 74.09% | 97.72% / 100.00% / 97.72% | 97.72% / 100.00% / 97.72% |
| 0.40 | unrevised | 14.32% (220) | 100.00% (1,536) | 25.98% / 25.45% / 25.91% | 36.65% / 100.00% / 36.59% | 100.00% / 100.00% / 100.00% | 100.00% / 100.00% / 100.00% |

At 0.40, the remaining 35 revised errors occurred on bank misses. Both Wave 32b readers retrieved all 1,501 retained revised values.

## Bank and revision telemetry

| Load | Bank | Code writes / offers | Code write rate | Displaced by code | Definition writes / offers | Definition write rate |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | Wave 32 | 0 / 0 | n/a | 0 | 48,909 / 71,124 | 68.77% |
| 0.00 | Wave 32b | 0 / 0 | n/a | 0 | 70,898 / 71,124 | 99.68% |
| 0.15 | Wave 32 | 3,596 / 99,604 | 3.61% | 3 | 48,882 / 71,124 | 68.73% |
| 0.15 | Wave 32b | 0 / 99,604 | 0.00% | 0 | 70,829 / 71,124 | 99.59% |
| 0.40 | Wave 32 | 6,936 / 192,328 | 3.61% | 1 | 48,874 / 71,124 | 68.72% |
| 0.40 | Wave 32b | 0 / 192,328 | 0.00% | 0 | 70,814 / 71,124 | 99.56% |

| Load | Reader | K16 recall on miss | Revised recall on miss | Revised old value retained | Revised obsolete prediction |
| --- | --- | --- | --- | --- | --- |
| 0.00 | W32 Neural | 26.52% | 24.81% | 6.90% | 24.48% |
| 0.00 | W32 Aligned | 26.52% | 23.87% | 6.90% | 10.03% |
| 0.00 | Learned | n/a | 0.00% | 2.86% | 2.86% |
| 0.00 | Aligned | n/a | 0.00% | 2.86% | 2.86% |
| 0.15 | W32 Neural | 24.41% | 25.98% | 6.97% | 24.54% |
| 0.15 | W32 Aligned | 24.41% | 25.61% | 6.97% | 9.64% |
| 0.15 | Learned | n/a | 0.00% | 2.93% | 2.93% |
| 0.15 | Aligned | n/a | 0.00% | 2.93% | 2.93% |
| 0.40 | W32 Neural | 25.76% | 23.20% | 7.42% | 25.91% |
| 0.40 | W32 Aligned | 25.76% | 22.42% | 7.42% | 11.00% |
| 0.40 | Learned | n/a | 0.00% | 2.28% | 2.28% |
| 0.40 | Aligned | n/a | 0.00% | 2.28% | 2.28% |

## Paired inference

The pairing unit is the seed, with n = 8 and df = 7 for estimable comparisons. Intervals are unadjusted 95% paired t intervals. Each row reports the gain of the first arm over the second. The bank code-write contrast is oriented so a positive gain denotes fewer writes. Holm correction is within each preregistered family.

### Bank retention and code suppression

| Load | Cell | Contrast | Gain (pp) | 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Wave 32b vs Wave 32 | +83.66 | [+80.72, +86.59] | 4.1519e-11 | 5.8126e-10 |
| 0.00 | K16 | Wave 32b vs Wave 32 | +77.08 | [+65.18, +88.99] | 1.223e-06 | 9.784e-06 |
| 0.00 | revised | Wave 32b vs Wave 32 | +31.77 | [+14.31, +49.23] | 0.0035585 | 0.0070036 |
| 0.00 | unrevised | Wave 32b vs Wave 32 | +85.55 | [+79.56, +91.53] | 5.1294e-09 | 5.1294e-08 |
| 0.15 | K8 | Wave 32b vs Wave 32 | +83.66 | [+80.72, +86.59] | 4.1519e-11 | 5.8126e-10 |
| 0.15 | K16 | Wave 32b vs Wave 32 | +77.08 | [+65.18, +88.99] | 1.223e-06 | 9.784e-06 |
| 0.15 | revised | Wave 32b vs Wave 32 | +31.90 | [+15.22, +48.58] | 0.0027267 | 0.0070036 |
| 0.15 | unrevised | Wave 32b vs Wave 32 | +85.61 | [+79.55, +91.68] | 5.6081e-09 | 5.1294e-08 |
| 0.40 | K8 | Wave 32b vs Wave 32 | +83.66 | [+80.72, +86.59] | 4.1519e-11 | 5.8126e-10 |
| 0.40 | K16 | Wave 32b vs Wave 32 | +77.08 | [+65.18, +88.99] | 1.223e-06 | 9.784e-06 |
| 0.40 | revised | Wave 32b vs Wave 32 | +31.12 | [+15.30, +46.94] | 0.0023345 | 0.0070036 |
| 0.40 | unrevised | Wave 32b vs Wave 32 | +85.68 | [+80.00, +91.35] | 3.5234e-09 | 3.8757e-08 |
| 0.15 | pooled code offers | Wave 32 vs Wave 32b | +3.60 | [+2.48, +4.71] | 0.00012465 | 0.00049859 |
| 0.40 | pooled code offers | Wave 32 vs Wave 32b | +3.60 | [+2.59, +4.61] | 6.574e-05 | 0.0003287 |

### Four-choice recall

| Load | Cell | Contrast | Gain (pp) | 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Learned vs W32 Neural | +74.28 | [+71.85, +76.71] | 2.5449e-11 | 4.0718e-10 |
| 0.00 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | K16 | Learned vs W32 Neural | +74.54 | [+72.25, +76.84] | 1.6813e-11 | 2.8582e-10 |
| 0.00 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | revised | Learned vs W32 Neural | +72.20 | [+69.61, +74.79] | 4.8738e-11 | 7.1477e-10 |
| 0.00 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | unrevised | Learned vs W32 Neural | +76.95 | [+75.01, +78.90] | 4.1817e-12 | 8.7816e-11 |
| 0.00 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K8 | Learned vs W32 Neural | +74.74 | [+72.48, +77.00] | 1.456e-11 | 2.6208e-10 |
| 0.15 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K16 | Learned vs W32 Neural | +75.46 | [+73.69, +77.22] | 2.4324e-12 | 5.7876e-11 |
| 0.15 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | revised | Learned vs W32 Neural | +70.57 | [+68.47, +72.68] | 1.3489e-11 | 2.563e-10 |
| 0.15 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | unrevised | Learned vs W32 Neural | +75.26 | [+73.50, +77.02] | 2.4115e-12 | 5.7876e-11 |
| 0.15 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K8 | Learned vs W32 Neural | +74.28 | [+72.39, +76.17] | 4.3977e-12 | 8.7953e-11 |
| 0.40 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K16 | Learned vs W32 Neural | +74.41 | [+70.37, +78.45] | 8.7951e-10 | 1.1434e-08 |
| 0.40 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | revised | Learned vs W32 Neural | +73.11 | [+71.34, +74.88] | 3.1265e-12 | 6.8783e-11 |
| 0.40 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | unrevised | Learned vs W32 Neural | +74.02 | [+71.38, +76.67] | 4.7651e-11 | 7.1477e-10 |
| 0.40 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |

### Unrestricted recall

| Load | Cell | Contrast | Gain (pp) | 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Learned vs W32 Neural | +74.28 | [+71.85, +76.71] | 2.5449e-11 | 4.0718e-10 |
| 0.00 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | K16 | Learned vs W32 Neural | +74.54 | [+72.25, +76.84] | 1.6813e-11 | 2.8582e-10 |
| 0.00 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | revised | Learned vs W32 Neural | +72.20 | [+69.61, +74.79] | 4.8738e-11 | 7.3106e-10 |
| 0.00 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | unrevised | Learned vs W32 Neural | +76.95 | [+75.01, +78.90] | 4.1817e-12 | 8.7816e-11 |
| 0.00 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K8 | Learned vs W32 Neural | +74.74 | [+72.48, +77.00] | 1.456e-11 | 2.6208e-10 |
| 0.15 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K16 | Learned vs W32 Neural | +75.46 | [+73.69, +77.22] | 2.4324e-12 | 5.7876e-11 |
| 0.15 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | revised | Learned vs W32 Neural | +70.57 | [+68.47, +72.68] | 1.3489e-11 | 2.563e-10 |
| 0.15 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | unrevised | Learned vs W32 Neural | +75.26 | [+73.50, +77.02] | 2.4115e-12 | 5.7876e-11 |
| 0.15 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K8 | Learned vs W32 Neural | +74.28 | [+72.39, +76.17] | 4.3977e-12 | 8.7953e-11 |
| 0.40 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K16 | Learned vs W32 Neural | +74.41 | [+70.37, +78.45] | 8.7951e-10 | 1.1434e-08 |
| 0.40 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | revised | Learned vs W32 Neural | +73.11 | [+71.34, +74.88] | 3.1265e-12 | 6.8783e-11 |
| 0.40 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | unrevised | Learned vs W32 Neural | +74.09 | [+71.37, +76.81] | 5.7388e-11 | 8.0343e-10 |
| 0.40 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |

### Recall given a bank hit

| Load | Cell | Contrast | Gain (pp) | 95% CI (pp) | Raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| 0.00 | K8 | Learned vs W32 Neural | +72.77 | [+63.49, +82.05] | 3.2996e-07 | 4.9494e-06 |
| 0.00 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | K16 | Learned vs W32 Neural | +78.87 | [+72.99, +84.75] | 8.0404e-09 | 1.6885e-07 |
| 0.00 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | revised | Learned vs W32 Neural | +74.66 | [+72.59, +76.74] | 8.1343e-12 | 1.8709e-10 |
| 0.00 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.00 | unrevised | Learned vs W32 Neural | +73.02 | [+64.68, +81.37] | 1.5488e-07 | 2.7879e-06 |
| 0.00 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K8 | Learned vs W32 Neural | +75.66 | [+69.44, +81.89] | 1.5895e-08 | 3.0201e-07 |
| 0.15 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | K16 | Learned vs W32 Neural | +72.49 | [+63.12, +81.85] | 3.5946e-07 | 5.0324e-06 |
| 0.15 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | revised | Learned vs W32 Neural | +73.98 | [+71.28, +76.67] | 5.415e-11 | 1.1913e-09 |
| 0.15 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.15 | unrevised | Learned vs W32 Neural | +75.31 | [+63.33, +87.28] | 1.4892e-06 | 1.9359e-05 |
| 0.15 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K8 | Learned vs W32 Neural | +71.98 | [+66.37, +77.59] | 1.0896e-08 | 2.1792e-07 |
| 0.40 | K8 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | K16 | Learned vs W32 Neural | +78.40 | [+69.36, +87.45] | 1.6527e-07 | 2.8095e-06 |
| 0.40 | K16 | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | revised | Learned vs W32 Neural | +74.80 | [+72.94, +76.67] | 3.8165e-12 | 9.1596e-11 |
| 0.40 | revised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |
| 0.40 | unrevised | Learned vs W32 Neural | +77.17 | [+67.53, +86.80] | 2.8424e-07 | 4.5479e-06 |
| 0.40 | unrevised | Learned vs Aligned | +0.00 | [+0.00, +0.00] | 1 | 1 |

### Noninferiority at 0.40

The one-sided null places Learned at least 2 percentage points below Aligned. Each of the four Holm-adjusted p-values of 0 comes from the preregistered zero-variation convention. Learned and Aligned tied at +0.00 percentage points on every seed, so the seed-gap variance was zero. Both reached exactly 100% for K16 four-choice recall and for K16 and revised recall given a hit. Revised four-choice recall tied at 97.72% overall, the shared bank-hit ceiling in that cell. These degenerate tests verify matched performance at the observed ceilings and provide no statistical power to assess differences beyond this setup.

| Outcome | Cell | Learned minus Aligned (pp) | One-sided raw p | Holm p |
| --- | --- | --- | --- | --- |
| Four-choice recall | K16 | +0.00 | 0 | 0 |
| Four-choice recall | revised | +0.00 | 0 | 0 |
| Recall given a hit | K16 | +0.00 | 0 | 0 |
| Recall given a hit | revised | +0.00 | 0 | 0 |

## Reproducibility

The freeze is `d4e29bf2cdb80fd4f4df5e3454249a017430bfc1`. The gated pre-freeze suite passed 391 tests with zero failures or skips. Future-token perturbations produced exactly 0.0 output delta for the four readers and identical traces for both banks. The raw-only training test fails on access to any generator annotation. The scoring test forces failure on early annotation access and verifies identical outputs and traces under changed provenance.

The run artifacts live on Host R under `/var/tmp/tmt-w32b-d52-retention-neural/`. The verifier matched the exclusive lock, eight fsynced journal rows, committed and checkout LF bytes, and JSON. It independently recomputed all 90 paired contrasts and their Holm corrections. There are zero tracked paths under `runs/`. Source, test, script, and preregistration bytes match the freeze.

| Run artifact | SHA-256 |
| --- | --- |
| `held_out.lock` | `428f1930bbd089f31ea88a8cedc0d6d0828a8191971dcb62e3ed581d2b465382` |
| `held_out.rows.jsonl` | `7e4ffb1057c4decc9ab87c896a0cc21787423659b274ee4403cd4cff56d47cb9` |
| `held_out.json` | `5b2fd76288946c1a009668a768a604b2e53e446906adf1897324342860686b9a` |
| `verify.py` | `68d1e7c18e47cc36360bd49662edffda97adc1eb3398974fc43bee897790b132` |

| Frozen file | LF SHA-256 |
| --- | --- |
| `src/tmt/model/w32b_retention_neural.py` | `d764f26d60a718ee7b236c59ab8e93cfd501856ab691f7bb86a7af7fd232f0f5` |
| `src/tmt/runtime/w32b_retention_neural.py` | `3225e798e3b6c88f11a10ef83f448fb320a36ee7bd079efd9ec11b35e293bc99` |
| `scripts/w32b_retention_neural_run.py` | `14d872a5781d0945da92643f90a2d9c616d6d2ce74548f2e6b22de8e76245a6f` |
| `test/runtime/test_w32b_retention_neural.py` | `2b00a5d7a3dfd2ba9305915ada5ed1b20c9a1b11524d30d8f0c63734edd11cd6` |
| `docs/w32b-d52-unsupervised-retention-neural-prereg.md` | `92e46e32cc0e125fce8c0bd5060c864f9e937bd5a7863877f72eb0437647a336` |

## Post-Audit Disclosure Note

This disclosure addresses M1, M2, and L1 from `VPS-AUDIT-CLAUDE-W32B-D52-RETENTION-NEURAL` (`67d5a7d1`).

- **M1 (writer cutoff).** Zero explicit labels reached model training or inference. The transition-count writer cutoff was selected on the development seeds using a provenance-based code/definition score audit. The preregistration documents this use of labels for hyperparameter threshold selection.
- **M2 (transfer scope).** Transfer within the synthetic Wave 32 generator uses held-out code distractors from the same closed 14-entry `CODE_SNIPPETS` pool on which the writer's transition counts were fitted. The pooled 0 / 192,328 code writes applies to that closed pool. With eight unseen synthetic code snippets, the audit measured an increase from 0/3,441 (0.00%) to 31/3,524 (0.88%) code writes and retention fell to 94% in one cell. In the non-adjacent layout (`~k=v\n`, query `?k=`), both Learned and Aligned fell to 25% four-choice chance. The one-byte adjacent predecessor is a hard scope requirement. Wave 33 investigates non-adjacent layouts further.
- **L1 (noninferiority).** The four Holm-adjusted p-values of 0 reflect zero seed-gap variance. Learned equaled Aligned at +0.00 percentage points on every seed. K16 four-choice recall and both given-hit comparisons tied at the exact 100% ceiling. Revised four-choice recall tied at 97.72% overall, the shared bank-hit ceiling for that cell. The degenerate tests verify these ceiling matches and provide no statistical power to assess differences beyond this setup.

The original report at `b8aa62913d9533878f69c3dc4103d7a06b22dd34` has LF SHA-256 `7eb177c2bd17d0f0c7a9d0f89f3e1bc8ef47813186784d976ac8fee425312147`. Its cut is at the end of the file, after the LF terminating the last frozen-file table row (16800 bytes, 202 lines). The revised report body before this note has LF SHA-256 `4089d91d098ee63831450682489b4ae05137f9d26868221ad563985de54e06ed`. Its cut is at the same last table row, including its terminating LF and excluding the blank line and heading that introduce this note (18161 bytes, 206 lines). All five frozen LF SHA-256 digests listed above remain unchanged from `d4e29bf2cdb80fd4f4df5e3454249a017430bfc1`.
