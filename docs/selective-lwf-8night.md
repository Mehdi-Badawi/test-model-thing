# Conflict-masked selective LwF over eight nights

Base `9a2334a844b9027f84b159b5303a1c932b102fe1`. Training code and masks were frozen at `57c6534dbf8875b1e5e1d7faac638de2860a3ae9` after dev selection and before the single held-out evaluation.

## Held-out findings

- **Selective Rolling** reached **76.79%** N8 revision-track overall, an 11.07-point improvement over Rolling Plain LwF and 1.07 points below Online. It met the disjoint, revised-latest, and obsolete targets. S3 and S4 reached 61.25% and 63.75%, up 28.75 and 26.25 points over Rolling Plain. At the N6 trough, overall accuracy rose from 55.25% to 63.75%.
- **Selective Dual** reached **75.71%** N8 revision-track overall, 2.14 points below Online. It also met the disjoint, revised-latest, and obsolete targets. Compared with Dual-Anchor Plain LwF, S3 rose from 56.25% to 63.75% and S4 fell from 63.75% to 48.75%. N6 overall was 66.25%, up from 64.50%.
- The **selective hybrid** reduced obsolete predictions from **29/80** (36.25%) to **6/80** (7.50%). Of probes learned at their revision boundary, 20/62 were obsolete at N8 with the plain hybrid and 6/80 with the selective hybrid. The selective hybrid reached 73.93% N8 revision overall, with lower N6 overall and lower N8 S3 recall than the plain hybrid.

## The N5–N6 collapse

The original held-out Rolling Plain run reached 91.56% N8 disjoint and 90.00% N8 revised latest. Its overall revision-track accuracy reached a low of 55.25% at N6 and ended at 65.71% at N8. S3 and S4 ended at 32.50% and 37.50%. Dual-Anchor Plain ended at 73.75% revision-track overall and Online at 77.86%.

The dev diagnosis instrumented the original unit-weight Rolling objective at the pre-update logits. For the observed token `y`, the CE logit gradient is `p_student - one_hot(y)` and the KL gradient is `p_student - p_teacher`. Positive KL gradient on `y` opposes the CE update to its logit. A negative dot product of the CE and KL gradients measures opposition across the full output row. Each night contributes 96 factual updates and 96 terminator updates across the three dev seeds. The N5 and N6 rows include all current updates, using prompt length to identify the prediction position.

| Track / night | Fact target opposes % | Mean positive fact pressure | Fact pressure at least CE / 96 | Fact dot < 0 % | Mean positive terminator pressure | Overall % | S3 % | S4 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| disjoint N4 | 89.58 | 0.2277 | 33 | 81.25 | 0.0004 | 90.10 | 93.75 | 100.00 |
| disjoint N5 | 83.33 | 0.2289 | 34 | 81.25 | 0.0008 | 94.58 | 100.00 | 100.00 |
| disjoint N6 | 89.58 | 0.2238 | 32 | 84.38 | 0.0001 | 90.97 | 89.58 | 95.83 |
| revisions N4 | 89.58 | 0.2277 | 33 | 81.25 | 0.0004 | 90.10 | 93.75 | 100.00 |
| revisions N5 | 84.38 | 0.2278 | 35 | 80.21 | 0.0012 | 84.72 | 83.33 | 95.83 |
| revisions N6 | 85.42 | 0.2441 | 32 | 84.38 | 0.0002 | 59.58 | 33.33 | 43.75 |

At N6, factual-target opposition was common on both tracks, and mean positive pressure was higher with revisions. In the paired dev run, S3/S4 fell from 89.58%/95.83% disjoint to 33.33%/43.75% with revisions. Rolling still reached 97.92% revised latest at that boundary. The current facts could overcome KL on their own probes while unchanged recall deteriorated. Online also fell on the revision track at N6. Together, these measurements show interference from the changed stream and quantify the additional opposing KL gradient on active targets. The contribution of individual parameters to the S3/S4 losses remains unresolved.

## Masking and selection

- The buffer-free arms use the original current-token CE stream. The rolling teacher is the pre-night slow model. The dual arm adds the pretrained origin teacher and uses one shared snapshot at N1. Each teacher gets its own detached weight, and the masked KL terms are averaged over the original teacher count.
- For the opposition mask the weight is `exp(-gamma * max(0, p_student(y) - p_teacher(y)) / max(1e-6, 1 - p_student(y)))`. The agreement candidate uses `p_teacher(y) ** gamma`. The online input is the observed next token and the current and frozen predictions. The scoring wrapper and revision bookkeeping are confined to scoring.
- The hybrid applies the same mask to wake-teacher and anchor KL. Its frozen baseline weights are wake KL 0.5 and anchor beta 4 at temperature 0.5. The candidate beta scales only the anchor term. After wake, a prior episode loses its replay slot if the stored wake teacher favored its observed target, the current fast student favors another token, and target log-probability fell by more than the buffer gap. A current wake episode fills each suppressed slot. The reservoir still samples arrivals uniformly and an episode can become eligible again on a later night.
- The two buffer-free arms read zero retained episodes and store zero prior bytes. Selective Hybrid has a six-episode cap (6,312 B, or 9.375% of the full 67,328 B payload). One teacher uses 26,420 B and two use 52,840 B. There are exactly 64 slow updates on every scored night. The benchmark makes zero LLM API calls.

| Candidate | Rule | Beta scale | Gamma | Hybrid buffer gap |
| --- | ---: | ---: | ---: | ---: |
| A | opposition | 1.0 | 0.5 | 0.5 |
| B | opposition | 1.0 | 2.0 | 1.0 |
| C | opposition | 1.0 | 8.0 | 2.0 |
| D | opposition | 0.25 | 2.0 | 1.0 |
| E | agreement | 1.0 | 0.5 | 1.0 |

The grid was evaluated only on dev seeds 11, 22, and 33. Selection maximized mean N8 revision-track overall accuracy minus the sum of shortfalls from 90% disjoint, 90% revised latest, and at most 10% obsolete for each buffer-free arm. The hybrid maximized the sum of N8 revision overall, disjoint overall, and revised latest minus obsolete rate. Mean S3/S4 recall broke score ties, followed by grid order. The frozen choices were B for Selective Rolling, A for Selective Dual, and D for Selective 10%-Buffer Hybrid.

## Dev and held-out results

All accuracy cells are percentages. Summary rows give means over seeds. S3 and S4 refer to unchanged facts on the revision track. The per-seed tables report overall latest-value accuracy on every night and the revision and unchanged-cohort breakdown at N8.

### Dev grid and baselines

| Arm | N5 revision overall | N6 revision overall | N8 disjoint | N8 revision overall | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 83.33 | 48.75 | 98.44 | 69.64 | 95.83 | 4.17 | 37.50 | 47.92 |
| Rolling Plain LwF | 84.72 | 59.58 | 91.93 | 72.92 | 91.67 | 8.33 | 43.75 | 50.00 |
| Dual-Anchor Plain LwF | 76.85 | 54.58 | 83.59 | 69.94 | 91.67 | 8.33 | 37.50 | 54.17 |
| 10%-Buffer Hybrid | 67.59 | 63.75 | 63.54 | 66.67 | 62.50 | 37.50 | 62.50 | 58.33 |
| Full CE Replay | 76.85 | 67.92 | 78.12 | 66.37 | 31.25 | 68.75 | 85.42 | 91.67 |
| Full Sleep Uniform KL | 77.78 | 68.33 | 74.74 | 70.83 | 37.50 | 62.50 | 91.67 | 87.50 |
| FormatControl | 50.93 | 52.92 | 46.61 | 52.98 | 64.58 | 35.42 | 43.75 | 52.08 |
| Selective Rolling (A) | 89.35 | 68.75 | 95.31 | 82.74 | 95.83 | 4.17 | 66.67 | 66.67 |
| Selective Rolling (B) | 84.26 | 68.75 | 99.48 | 83.33 | 100.00 | 0.00 | 75.00 | 62.50 |
| Selective Rolling (C) | 90.74 | 59.58 | 98.96 | 74.11 | 100.00 | 0.00 | 62.50 | 45.83 |
| Selective Rolling (D) | 80.56 | 50.42 | 94.27 | 65.18 | 100.00 | 0.00 | 20.83 | 29.17 |
| Selective Rolling (E) | 83.33 | 72.50 | 94.01 | 78.57 | 100.00 | 0.00 | 52.08 | 66.67 |
| Selective Dual (A) | 90.74 | 70.42 | 97.92 | 88.69 | 95.83 | 4.17 | 83.33 | 91.67 |
| Selective Dual (B) | 92.59 | 60.00 | 100.00 | 78.87 | 100.00 | 0.00 | 52.08 | 54.17 |
| Selective Dual (C) | 93.52 | 61.25 | 99.48 | 76.19 | 100.00 | 0.00 | 54.17 | 45.83 |
| Selective Dual (D) | 73.15 | 53.33 | 96.35 | 65.18 | 100.00 | 0.00 | 20.83 | 29.17 |
| Selective Dual (E) | 80.09 | 57.08 | 94.79 | 67.56 | 95.83 | 4.17 | 37.50 | 29.17 |
| Selective 10%-Buffer Hybrid (A) | 83.33 | 67.08 | 82.55 | 77.38 | 87.50 | 12.50 | 52.08 | 79.17 |
| Selective 10%-Buffer Hybrid (B) | 91.67 | 78.33 | 97.92 | 83.04 | 91.67 | 8.33 | 58.33 | 66.67 |
| Selective 10%-Buffer Hybrid (C) | 88.89 | 80.83 | 96.88 | 88.39 | 87.50 | 12.50 | 85.42 | 83.33 |
| Selective 10%-Buffer Hybrid (D) | 70.37 | 63.75 | 94.27 | 78.57 | 100.00 | 0.00 | 45.83 | 87.50 |
| Selective 10%-Buffer Hybrid (E) | 74.07 | 59.58 | 86.98 | 76.79 | 83.33 | 16.67 | 50.00 | 70.83 |

### Held-out fixed comparison

| Arm | N5 revision overall | N6 revision overall | N8 disjoint | N8 revision overall | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 73.89 | 66.50 | 97.66 | 77.86 | 96.25 | 3.75 | 45.00 | 70.00 |
| Rolling Plain LwF | 65.83 | 55.25 | 91.56 | 65.71 | 90.00 | 10.00 | 32.50 | 37.50 |
| Dual-Anchor Plain LwF | 74.72 | 64.50 | 87.50 | 73.75 | 78.75 | 21.25 | 56.25 | 63.75 |
| 10%-Buffer Hybrid | 62.22 | 69.75 | 70.00 | 63.21 | 63.75 | 36.25 | 57.50 | 53.75 |
| Full CE Replay | 71.67 | 71.25 | 77.97 | 67.50 | 38.75 | 61.25 | 77.50 | 71.25 |
| Full Sleep Uniform KL | 68.06 | 70.00 | 74.53 | 68.93 | 38.75 | 61.25 | 80.00 | 75.00 |
| FormatControl | 47.78 | 48.75 | 49.69 | 48.04 | 50.00 | 50.00 | 50.00 | 47.50 |
| Selective Rolling (B) | 72.50 | 63.75 | 97.97 | 76.79 | 97.50 | 2.50 | 61.25 | 63.75 |
| Selective Dual (A) | 74.44 | 66.25 | 98.75 | 75.71 | 96.25 | 3.75 | 63.75 | 48.75 |
| Selective 10%-Buffer Hybrid (D) | 76.67 | 55.00 | 98.75 | 73.93 | 92.50 | 7.50 | 32.50 | 60.00 |

### Held-out S3 and S4 recovery

| Arm | N4 S3 / S4 | N5 S3 / S4 | N6 S3 / S4 | N7 S3 / S4 | N8 S3 / S4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 / 100.00 | 73.75 / 78.75 | 36.25 / 71.25 | 45.00 / 62.50 | 45.00 / 70.00 |
| Rolling Plain LwF | 93.75 / 98.75 | 63.75 / 66.25 | 35.00 / 32.50 | 28.75 / 41.25 | 32.50 / 37.50 |
| Dual-Anchor Plain LwF | 81.25 / 97.50 | 70.00 / 86.25 | 40.00 / 62.50 | 41.25 / 55.00 | 56.25 / 63.75 |
| 10%-Buffer Hybrid | 62.50 / 82.50 | 53.75 / 62.50 | 65.00 / 67.50 | 65.00 / 55.00 | 57.50 / 53.75 |
| Full CE Replay | 83.75 / 71.25 | 77.50 / 67.50 | 77.50 / 72.50 | 77.50 / 72.50 | 77.50 / 71.25 |
| Full Sleep Uniform KL | 76.25 / 71.25 | 72.50 / 60.00 | 78.75 / 72.50 | 80.00 / 85.00 | 80.00 / 75.00 |
| FormatControl | 50.00 / 48.75 | 50.00 / 50.00 | 50.00 / 48.75 | 50.00 / 47.50 | 50.00 / 47.50 |
| Selective Rolling (B) | 100.00 / 100.00 | 71.25 / 77.50 | 58.75 / 55.00 | 48.75 / 56.25 | 61.25 / 63.75 |
| Selective Dual (A) | 100.00 / 100.00 | 83.75 / 78.75 | 65.00 / 50.00 | 55.00 / 42.50 | 63.75 / 48.75 |
| Selective 10%-Buffer Hybrid (D) | 100.00 / 100.00 | 72.50 / 78.75 | 23.75 / 40.00 | 37.50 / 48.75 | 32.50 / 60.00 |

### Held-out N8 revision outcomes

Each arm has 80 revised probes across the five seeds. A probe counts as learned at arrival if it favored the new value immediately after N5 or N6. Reverted probes are from this learned subset and favor the obsolete value at N8. Obsolete without boundary uptake counts the remaining obsolete probes. Ties are separate.

| Arm | Latest | Obsolete | Tie | Learned at arrival | Reverted at N8 | Obsolete without boundary uptake |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 77 | 3 | 0 | 80 | 3 | 0 |
| Rolling Plain LwF | 72 | 8 | 0 | 78 | 8 | 0 |
| Dual-Anchor Plain LwF | 63 | 17 | 0 | 78 | 15 | 2 |
| 10%-Buffer Hybrid | 51 | 29 | 0 | 62 | 20 | 9 |
| Full CE Replay | 31 | 49 | 0 | 30 | 7 | 42 |
| Full Sleep Uniform KL | 31 | 49 | 0 | 29 | 5 | 44 |
| FormatControl | 40 | 40 | 0 | 39 | 0 | 40 |
| Selective Rolling (B) | 78 | 2 | 0 | 80 | 2 | 0 |
| Selective Dual (A) | 77 | 3 | 0 | 80 | 3 | 0 |
| Selective 10%-Buffer Hybrid (D) | 74 | 6 | 0 | 80 | 6 | 0 |

| Selective hybrid slots suppressed | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | Total / 240 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| disjoint | 6 | 2 | 4 | 2 | 1 | 2 | 7 | 0 | 24/240 |
| revisions | 6 | 2 | 4 | 2 | 10 | 11 | 8 | 8 | 51/240 |

The hybrid jointly changes the KL objective and prior-slot selection. The comparison measures their combined effect. The suppressed-slot counts show the replay filter fired and do not identify revised facts.

<details>
<summary>Dev disjoint per-seed results</summary>

### Seed 11

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 78.12 | 77.08 | 85.94 | 95.00 | 94.79 | 92.86 | 96.88 |
| Rolling Plain LwF | 100.00 | 87.50 | 89.58 | 89.06 | 100.00 | 96.88 | 96.43 | 93.75 |
| Dual-Anchor Plain LwF | 100.00 | 93.75 | 91.67 | 93.75 | 88.75 | 91.67 | 94.64 | 92.97 |
| 10%-Buffer Hybrid | 75.00 | 87.50 | 87.50 | 82.81 | 83.75 | 84.38 | 78.57 | 81.25 |
| Full CE Replay | 62.50 | 87.50 | 79.17 | 84.38 | 85.00 | 81.25 | 75.89 | 83.59 |
| Full Sleep Uniform KL | 62.50 | 87.50 | 83.33 | 85.94 | 87.50 | 80.21 | 80.36 | 82.81 |
| FormatControl | 43.75 | 37.50 | 39.58 | 45.31 | 46.25 | 45.83 | 46.43 | 46.88 |
| Selective Rolling (A) | 100.00 | 84.38 | 77.08 | 87.50 | 88.75 | 91.67 | 89.29 | 89.06 |
| Selective Rolling (B) | 100.00 | 100.00 | 91.67 | 95.31 | 98.75 | 97.92 | 100.00 | 100.00 |
| Selective Rolling (C) | 100.00 | 100.00 | 95.83 | 95.31 | 98.75 | 97.92 | 98.21 | 98.44 |
| Selective Rolling (D) | 100.00 | 100.00 | 91.67 | 84.38 | 87.50 | 78.12 | 79.46 | 84.38 |
| Selective Rolling (E) | 87.50 | 81.25 | 83.33 | 84.38 | 92.50 | 93.75 | 93.75 | 96.88 |
| Selective Dual (A) | 100.00 | 93.75 | 81.25 | 89.06 | 95.00 | 95.83 | 99.11 | 96.88 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.96 | 100.00 | 100.00 |
| Selective Dual (C) | 100.00 | 93.75 | 85.42 | 96.88 | 96.25 | 98.96 | 98.21 | 100.00 |
| Selective Dual (D) | 100.00 | 100.00 | 91.67 | 85.94 | 92.50 | 81.25 | 80.36 | 90.62 |
| Selective Dual (E) | 87.50 | 87.50 | 85.42 | 93.75 | 97.50 | 95.83 | 96.43 | 99.22 |
| Selective 10%-Buffer Hybrid (A) | 68.75 | 68.75 | 70.83 | 81.25 | 72.50 | 76.04 | 77.68 | 80.47 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 71.88 | 77.08 | 81.25 | 92.50 | 91.67 | 91.07 | 93.75 |
| Selective 10%-Buffer Hybrid (C) | 93.75 | 87.50 | 95.83 | 93.75 | 97.50 | 97.92 | 98.21 | 93.75 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 90.62 | 66.67 | 75.00 | 88.75 | 86.46 | 89.29 | 89.06 |
| Selective 10%-Buffer Hybrid (E) | 100.00 | 81.25 | 91.67 | 93.75 | 97.50 | 91.67 | 92.86 | 93.75 |

### Seed 22

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 95.83 | 100.00 | 97.50 | 97.92 | 100.00 | 98.44 |
| Rolling Plain LwF | 87.50 | 87.50 | 87.50 | 84.38 | 88.75 | 78.12 | 82.14 | 89.84 |
| Dual-Anchor Plain LwF | 87.50 | 87.50 | 87.50 | 85.94 | 80.00 | 84.38 | 90.18 | 84.38 |
| 10%-Buffer Hybrid | 62.50 | 75.00 | 68.75 | 65.62 | 73.75 | 78.12 | 58.93 | 40.62 |
| Full CE Replay | 87.50 | 90.62 | 89.58 | 85.94 | 77.50 | 81.25 | 78.57 | 78.12 |
| Full Sleep Uniform KL | 87.50 | 75.00 | 87.50 | 87.50 | 80.00 | 77.08 | 76.79 | 69.53 |
| FormatControl | 50.00 | 59.38 | 47.92 | 48.44 | 43.75 | 40.62 | 41.96 | 42.97 |
| Selective Rolling (A) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 90.62 | 98.21 | 98.44 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.44 |
| Selective Rolling (C) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 97.92 | 100.00 | 98.44 |
| Selective Rolling (D) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 91.67 | 100.00 | 98.44 |
| Selective Rolling (E) | 100.00 | 100.00 | 87.50 | 89.06 | 96.25 | 90.62 | 87.50 | 89.84 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 100.00 | 98.21 | 98.44 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.21 | 100.00 |
| Selective Dual (C) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.96 | 98.21 | 98.44 |
| Selective Dual (D) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 91.67 | 100.00 | 98.44 |
| Selective Dual (E) | 100.00 | 100.00 | 87.50 | 89.06 | 87.50 | 89.58 | 91.07 | 87.50 |
| Selective 10%-Buffer Hybrid (A) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 97.92 | 98.21 | 96.88 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective 10%-Buffer Hybrid (C) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.11 | 98.44 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 96.88 | 95.00 | 95.83 | 96.43 | 95.31 |
| Selective 10%-Buffer Hybrid (E) | 87.50 | 87.50 | 87.50 | 85.94 | 90.00 | 79.17 | 80.36 | 79.69 |

### Seed 33

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 95.00 | 100.00 | 100.00 | 100.00 |
| Rolling Plain LwF | 62.50 | 93.75 | 95.83 | 96.88 | 95.00 | 97.92 | 94.64 | 92.19 |
| Dual-Anchor Plain LwF | 62.50 | 81.25 | 83.33 | 87.50 | 82.50 | 91.67 | 85.71 | 73.44 |
| 10%-Buffer Hybrid | 50.00 | 62.50 | 50.00 | 50.00 | 57.50 | 66.67 | 57.14 | 68.75 |
| Full CE Replay | 100.00 | 87.50 | 87.50 | 84.38 | 77.50 | 81.25 | 76.79 | 72.66 |
| Full Sleep Uniform KL | 87.50 | 93.75 | 87.50 | 84.38 | 75.00 | 79.17 | 73.21 | 71.88 |
| FormatControl | 50.00 | 50.00 | 52.08 | 51.56 | 47.50 | 46.88 | 50.89 | 50.00 |
| Selective Rolling (A) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 97.92 | 98.21 | 98.44 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 100.00 | 100.00 | 100.00 |
| Selective Rolling (C) | 100.00 | 100.00 | 100.00 | 100.00 | 98.75 | 100.00 | 100.00 | 100.00 |
| Selective Rolling (D) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 100.00 | 100.00 | 100.00 |
| Selective Rolling (E) | 100.00 | 93.75 | 97.92 | 93.75 | 92.50 | 93.75 | 94.64 | 95.31 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 97.50 | 100.00 | 98.21 | 98.44 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective Dual (C) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective Dual (D) | 100.00 | 100.00 | 95.83 | 100.00 | 97.50 | 100.00 | 100.00 | 100.00 |
| Selective Dual (E) | 100.00 | 100.00 | 95.83 | 96.88 | 97.50 | 97.92 | 98.21 | 97.66 |
| Selective 10%-Buffer Hybrid (A) | 87.50 | 75.00 | 87.50 | 84.38 | 77.50 | 68.75 | 71.43 | 70.31 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.21 | 100.00 |
| Selective 10%-Buffer Hybrid (C) | 100.00 | 100.00 | 100.00 | 93.75 | 100.00 | 100.00 | 98.21 | 98.44 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 98.44 |
| Selective 10%-Buffer Hybrid (E) | 87.50 | 90.62 | 87.50 | 93.75 | 90.00 | 93.75 | 96.43 | 87.50 |

</details>

<details>
<summary>Dev revisions per-seed results</summary>

### Seed 11

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 78.12 | 77.08 | 85.94 | 83.33 | 55.00 | 73.96 | 76.79 | 87.50 | 12.50 | 50.00 | 87.50 | 2/16 |
| Rolling Plain LwF | 100.00 | 87.50 | 89.58 | 89.06 | 87.50 | 60.00 | 73.96 | 83.04 | 87.50 | 12.50 | 56.25 | 87.50 | 2/16 |
| Dual-Anchor Plain LwF | 100.00 | 93.75 | 91.67 | 93.75 | 83.33 | 53.75 | 71.88 | 71.43 | 93.75 | 6.25 | 56.25 | 43.75 | 1/16 |
| 10%-Buffer Hybrid | 75.00 | 87.50 | 87.50 | 82.81 | 75.00 | 80.00 | 80.21 | 77.68 | 62.50 | 37.50 | 87.50 | 81.25 | 4/12 |
| Full CE Replay | 62.50 | 87.50 | 79.17 | 84.38 | 79.17 | 70.00 | 75.00 | 69.64 | 37.50 | 62.50 | 87.50 | 87.50 | 2/6 |
| Full Sleep Uniform KL | 62.50 | 87.50 | 83.33 | 85.94 | 80.56 | 68.75 | 67.71 | 75.00 | 37.50 | 62.50 | 100.00 | 87.50 | 4/4 |
| FormatControl | 43.75 | 37.50 | 39.58 | 45.31 | 51.39 | 57.50 | 56.25 | 55.36 | 81.25 | 18.75 | 43.75 | 56.25 | 0/13 |
| Selective Rolling (A) | 100.00 | 84.38 | 77.08 | 87.50 | 93.06 | 71.25 | 83.33 | 87.50 | 87.50 | 12.50 | 87.50 | 62.50 | 2/16 |
| Selective Rolling (B) | 100.00 | 100.00 | 91.67 | 95.31 | 86.11 | 80.00 | 80.21 | 92.86 | 100.00 | 0.00 | 87.50 | 87.50 | 0/16 |
| Selective Rolling (C) | 100.00 | 100.00 | 95.83 | 95.31 | 79.17 | 60.00 | 68.75 | 72.32 | 100.00 | 0.00 | 75.00 | 25.00 | 0/16 |
| Selective Rolling (D) | 100.00 | 100.00 | 91.67 | 84.38 | 69.44 | 47.50 | 63.54 | 69.64 | 100.00 | 0.00 | 25.00 | 62.50 | 0/16 |
| Selective Rolling (E) | 87.50 | 81.25 | 83.33 | 84.38 | 86.11 | 80.00 | 88.54 | 92.86 | 100.00 | 0.00 | 100.00 | 100.00 | 0/15 |
| Selective Dual (A) | 100.00 | 93.75 | 81.25 | 89.06 | 94.44 | 66.25 | 80.21 | 87.50 | 87.50 | 12.50 | 87.50 | 75.00 | 2/16 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 90.28 | 58.75 | 66.67 | 83.04 | 100.00 | 0.00 | 68.75 | 62.50 | 0/16 |
| Selective Dual (C) | 100.00 | 93.75 | 85.42 | 96.88 | 91.67 | 43.75 | 62.50 | 67.86 | 100.00 | 0.00 | 50.00 | 0.00 | 0/16 |
| Selective Dual (D) | 100.00 | 100.00 | 91.67 | 85.94 | 73.61 | 55.00 | 64.58 | 64.29 | 100.00 | 0.00 | 12.50 | 50.00 | 0/16 |
| Selective Dual (E) | 87.50 | 87.50 | 85.42 | 93.75 | 93.06 | 52.50 | 59.38 | 66.07 | 87.50 | 12.50 | 37.50 | 37.50 | 2/16 |
| Selective 10%-Buffer Hybrid (A) | 68.75 | 68.75 | 70.83 | 81.25 | 80.56 | 60.00 | 70.83 | 77.68 | 75.00 | 25.00 | 56.25 | 75.00 | 2/14 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 71.88 | 77.08 | 81.25 | 86.11 | 95.00 | 97.92 | 95.54 | 87.50 | 12.50 | 87.50 | 100.00 | 2/16 |
| Selective 10%-Buffer Hybrid (C) | 93.75 | 87.50 | 95.83 | 93.75 | 91.67 | 85.00 | 85.42 | 83.93 | 87.50 | 12.50 | 87.50 | 75.00 | 2/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 90.62 | 66.67 | 75.00 | 79.17 | 62.50 | 64.58 | 73.21 | 100.00 | 0.00 | 37.50 | 87.50 | 0/16 |
| Selective 10%-Buffer Hybrid (E) | 100.00 | 81.25 | 91.67 | 93.75 | 72.22 | 47.50 | 68.75 | 78.57 | 50.00 | 50.00 | 62.50 | 75.00 | 8/16 |

### Seed 22

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 95.83 | 100.00 | 77.78 | 53.75 | 75.00 | 75.89 | 100.00 | 0.00 | 62.50 | 56.25 | 0/16 |
| Rolling Plain LwF | 87.50 | 87.50 | 87.50 | 84.38 | 75.00 | 56.25 | 59.38 | 57.14 | 87.50 | 12.50 | 12.50 | 0.00 | 2/16 |
| Dual-Anchor Plain LwF | 87.50 | 87.50 | 87.50 | 85.94 | 69.44 | 52.50 | 67.71 | 69.64 | 100.00 | 0.00 | 6.25 | 68.75 | 0/16 |
| 10%-Buffer Hybrid | 62.50 | 75.00 | 68.75 | 65.62 | 66.67 | 65.00 | 60.42 | 57.14 | 50.00 | 50.00 | 50.00 | 37.50 | 4/12 |
| Full CE Replay | 87.50 | 90.62 | 89.58 | 85.94 | 75.00 | 67.50 | 68.75 | 60.71 | 25.00 | 75.00 | 87.50 | 87.50 | 4/6 |
| Full Sleep Uniform KL | 87.50 | 75.00 | 87.50 | 87.50 | 75.00 | 62.50 | 66.67 | 66.07 | 37.50 | 62.50 | 87.50 | 87.50 | 2/4 |
| FormatControl | 50.00 | 59.38 | 47.92 | 48.44 | 51.39 | 48.75 | 48.96 | 49.11 | 56.25 | 43.75 | 25.00 | 50.00 | 0/9 |
| Selective Rolling (A) | 100.00 | 100.00 | 100.00 | 100.00 | 86.11 | 92.50 | 82.29 | 92.86 | 100.00 | 0.00 | 100.00 | 100.00 | 0/16 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 81.25 | 87.50 | 87.50 | 100.00 | 0.00 | 100.00 | 75.00 | 0/16 |
| Selective Rolling (C) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 80.00 | 87.50 | 91.07 | 100.00 | 0.00 | 100.00 | 100.00 | 0/16 |
| Selective Rolling (D) | 100.00 | 100.00 | 100.00 | 100.00 | 80.56 | 61.25 | 63.54 | 62.50 | 100.00 | 0.00 | 25.00 | 12.50 | 0/16 |
| Selective Rolling (E) | 100.00 | 100.00 | 87.50 | 89.06 | 80.56 | 63.75 | 65.62 | 63.39 | 100.00 | 0.00 | 12.50 | 25.00 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 86.11 | 68.75 | 89.58 | 92.86 | 100.00 | 0.00 | 100.00 | 100.00 | 0/16 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 93.06 | 78.75 | 85.42 | 92.86 | 100.00 | 0.00 | 87.50 | 100.00 | 0/16 |
| Selective Dual (C) | 100.00 | 100.00 | 100.00 | 100.00 | 91.67 | 80.00 | 85.42 | 92.86 | 100.00 | 0.00 | 87.50 | 100.00 | 0/16 |
| Selective Dual (D) | 100.00 | 100.00 | 100.00 | 100.00 | 69.44 | 67.50 | 77.08 | 71.43 | 100.00 | 0.00 | 50.00 | 37.50 | 0/16 |
| Selective Dual (E) | 100.00 | 100.00 | 87.50 | 89.06 | 88.89 | 58.75 | 65.62 | 65.18 | 100.00 | 0.00 | 25.00 | 12.50 | 0/16 |
| Selective 10%-Buffer Hybrid (A) | 100.00 | 100.00 | 100.00 | 100.00 | 97.22 | 71.25 | 66.67 | 83.04 | 100.00 | 0.00 | 50.00 | 87.50 | 0/15 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 52.50 | 58.33 | 64.29 | 100.00 | 0.00 | 0.00 | 12.50 | 0/16 |
| Selective 10%-Buffer Hybrid (C) | 100.00 | 100.00 | 100.00 | 100.00 | 97.22 | 87.50 | 87.50 | 86.61 | 100.00 | 0.00 | 68.75 | 75.00 | 0/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 96.88 | 83.33 | 82.50 | 83.33 | 85.71 | 100.00 | 0.00 | 62.50 | 100.00 | 0/16 |
| Selective 10%-Buffer Hybrid (E) | 87.50 | 87.50 | 87.50 | 85.94 | 72.22 | 63.75 | 58.33 | 66.07 | 100.00 | 0.00 | 12.50 | 50.00 | 0/16 |

### Seed 33

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 88.89 | 37.50 | 51.04 | 56.25 | 100.00 | 0.00 | 0.00 | 0.00 | 0/16 |
| Rolling Plain LwF | 62.50 | 93.75 | 95.83 | 96.88 | 91.67 | 62.50 | 77.08 | 78.57 | 100.00 | 0.00 | 62.50 | 62.50 | 0/16 |
| Dual-Anchor Plain LwF | 62.50 | 81.25 | 83.33 | 87.50 | 77.78 | 57.50 | 66.67 | 68.75 | 81.25 | 18.75 | 50.00 | 50.00 | 3/16 |
| 10%-Buffer Hybrid | 50.00 | 62.50 | 50.00 | 50.00 | 61.11 | 46.25 | 60.42 | 65.18 | 75.00 | 25.00 | 50.00 | 56.25 | 0/12 |
| Full CE Replay | 100.00 | 87.50 | 87.50 | 84.38 | 76.39 | 66.25 | 66.67 | 68.75 | 31.25 | 68.75 | 81.25 | 100.00 | 1/4 |
| Full Sleep Uniform KL | 87.50 | 93.75 | 87.50 | 84.38 | 77.78 | 73.75 | 73.96 | 71.43 | 37.50 | 62.50 | 87.50 | 87.50 | 0/6 |
| FormatControl | 50.00 | 50.00 | 52.08 | 51.56 | 50.00 | 52.50 | 56.25 | 54.46 | 56.25 | 43.75 | 62.50 | 50.00 | 0/9 |
| Selective Rolling (A) | 100.00 | 100.00 | 100.00 | 100.00 | 88.89 | 42.50 | 69.79 | 67.86 | 100.00 | 0.00 | 12.50 | 37.50 | 0/16 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 72.22 | 45.00 | 64.58 | 69.64 | 100.00 | 0.00 | 37.50 | 25.00 | 0/16 |
| Selective Rolling (C) | 100.00 | 100.00 | 100.00 | 100.00 | 98.61 | 38.75 | 50.00 | 58.93 | 100.00 | 0.00 | 12.50 | 12.50 | 0/16 |
| Selective Rolling (D) | 100.00 | 100.00 | 100.00 | 100.00 | 91.67 | 42.50 | 56.25 | 63.39 | 100.00 | 0.00 | 12.50 | 12.50 | 0/16 |
| Selective Rolling (E) | 100.00 | 93.75 | 97.92 | 93.75 | 83.33 | 73.75 | 76.04 | 79.46 | 100.00 | 0.00 | 43.75 | 75.00 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 91.67 | 76.25 | 85.42 | 85.71 | 100.00 | 0.00 | 62.50 | 100.00 | 0/16 |
| Selective Dual (B) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 42.50 | 54.17 | 60.71 | 100.00 | 0.00 | 0.00 | 0.00 | 0/16 |
| Selective Dual (C) | 100.00 | 100.00 | 100.00 | 100.00 | 97.22 | 60.00 | 59.38 | 67.86 | 100.00 | 0.00 | 25.00 | 37.50 | 0/16 |
| Selective Dual (D) | 100.00 | 100.00 | 95.83 | 100.00 | 76.39 | 37.50 | 54.17 | 59.82 | 100.00 | 0.00 | 0.00 | 0.00 | 0/16 |
| Selective Dual (E) | 100.00 | 100.00 | 95.83 | 96.88 | 58.33 | 60.00 | 66.67 | 71.43 | 100.00 | 0.00 | 50.00 | 37.50 | 0/16 |
| Selective 10%-Buffer Hybrid (A) | 87.50 | 75.00 | 87.50 | 84.38 | 72.22 | 70.00 | 77.08 | 71.43 | 87.50 | 12.50 | 50.00 | 75.00 | 2/16 |
| Selective 10%-Buffer Hybrid (B) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 87.50 | 88.54 | 89.29 | 87.50 | 12.50 | 87.50 | 87.50 | 2/16 |
| Selective 10%-Buffer Hybrid (C) | 100.00 | 100.00 | 100.00 | 93.75 | 77.78 | 70.00 | 79.17 | 94.64 | 75.00 | 25.00 | 100.00 | 100.00 | 4/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 48.61 | 46.25 | 75.00 | 76.79 | 100.00 | 0.00 | 37.50 | 75.00 | 0/16 |
| Selective 10%-Buffer Hybrid (E) | 87.50 | 90.62 | 87.50 | 93.75 | 77.78 | 67.50 | 77.08 | 85.71 | 100.00 | 0.00 | 75.00 | 87.50 | 0/16 |

</details>

<details>
<summary>Held-out disjoint per-seed results</summary>

### Seed 44

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 96.88 | 100.00 | 96.88 | 67.86 | 89.84 |
| Rolling Plain LwF | 87.50 | 100.00 | 100.00 | 100.00 | 100.00 | 97.92 | 98.21 | 100.00 |
| Dual-Anchor Plain LwF | 87.50 | 96.88 | 100.00 | 93.75 | 90.00 | 91.67 | 92.86 | 90.62 |
| 10%-Buffer Hybrid | 62.50 | 62.50 | 62.50 | 59.38 | 67.50 | 65.62 | 69.64 | 68.75 |
| Full CE Replay | 100.00 | 93.75 | 91.67 | 79.69 | 73.75 | 75.00 | 71.43 | 67.97 |
| Full Sleep Uniform KL | 87.50 | 78.12 | 85.42 | 79.69 | 70.00 | 77.08 | 73.21 | 65.62 |
| FormatControl | 50.00 | 53.12 | 56.25 | 54.69 | 53.75 | 55.21 | 52.68 | 52.34 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 95.31 | 97.50 | 91.67 | 84.82 | 91.41 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 96.88 | 87.50 | 90.62 | 79.46 | 93.75 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 96.88 | 92.50 | 96.88 | 96.43 | 96.88 |

### Seed 55

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Rolling Plain LwF | 75.00 | 75.00 | 75.00 | 92.19 | 97.50 | 97.92 | 92.86 | 99.22 |
| Dual-Anchor Plain LwF | 75.00 | 78.12 | 75.00 | 87.50 | 92.50 | 97.92 | 88.39 | 97.66 |
| 10%-Buffer Hybrid | 100.00 | 56.25 | 77.08 | 81.25 | 77.50 | 77.08 | 75.00 | 75.00 |
| Full CE Replay | 100.00 | 96.88 | 100.00 | 93.75 | 88.75 | 85.42 | 81.25 | 82.03 |
| Full Sleep Uniform KL | 62.50 | 78.12 | 75.00 | 75.00 | 81.25 | 86.46 | 76.79 | 81.25 |
| FormatControl | 37.50 | 43.75 | 43.75 | 46.88 | 53.75 | 52.08 | 48.21 | 50.78 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 98.75 | 100.00 | 100.00 | 100.00 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Seed 66

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 91.67 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Rolling Plain LwF | 100.00 | 87.50 | 85.42 | 90.62 | 87.50 | 82.29 | 91.07 | 90.62 |
| Dual-Anchor Plain LwF | 100.00 | 90.62 | 95.83 | 84.38 | 97.50 | 79.17 | 92.86 | 91.41 |
| 10%-Buffer Hybrid | 75.00 | 84.38 | 72.92 | 78.12 | 72.50 | 68.75 | 70.54 | 78.12 |
| Full CE Replay | 100.00 | 93.75 | 81.25 | 84.38 | 82.50 | 85.42 | 73.21 | 76.56 |
| Full Sleep Uniform KL | 100.00 | 87.50 | 87.50 | 78.12 | 82.50 | 82.29 | 75.00 | 75.00 |
| FormatControl | 75.00 | 56.25 | 54.17 | 54.69 | 56.25 | 55.21 | 50.89 | 50.78 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

### Seed 77

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 95.00 | 100.00 | 100.00 | 100.00 |
| Rolling Plain LwF | 100.00 | 90.62 | 95.83 | 90.62 | 86.25 | 87.50 | 92.86 | 89.84 |
| Dual-Anchor Plain LwF | 100.00 | 87.50 | 91.67 | 81.25 | 83.75 | 76.04 | 83.04 | 80.47 |
| 10%-Buffer Hybrid | 25.00 | 87.50 | 72.92 | 81.25 | 72.50 | 66.67 | 66.07 | 66.41 |
| Full CE Replay | 100.00 | 75.00 | 87.50 | 84.38 | 83.75 | 86.46 | 84.82 | 85.94 |
| Full Sleep Uniform KL | 87.50 | 78.12 | 91.67 | 84.38 | 85.00 | 81.25 | 80.36 | 81.25 |
| FormatControl | 50.00 | 50.00 | 50.00 | 50.00 | 55.00 | 54.17 | 53.57 | 52.34 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 96.88 | 97.50 | 100.00 | 100.00 | 98.44 |
| Selective Dual (A) | 100.00 | 100.00 | 95.83 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 96.25 | 100.00 | 98.21 | 100.00 |

### Seed 88

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 93.75 | 95.83 | 96.88 | 97.50 | 97.92 | 98.21 | 98.44 |
| Rolling Plain LwF | 68.75 | 93.75 | 68.75 | 82.81 | 71.25 | 89.58 | 70.54 | 78.12 |
| Dual-Anchor Plain LwF | 68.75 | 93.75 | 58.33 | 78.12 | 78.75 | 73.96 | 74.11 | 77.34 |
| 10%-Buffer Hybrid | 75.00 | 62.50 | 62.50 | 62.50 | 57.50 | 79.17 | 70.54 | 61.72 |
| Full CE Replay | 93.75 | 100.00 | 95.83 | 87.50 | 85.00 | 81.25 | 79.46 | 77.34 |
| Full Sleep Uniform KL | 75.00 | 65.62 | 77.08 | 76.56 | 73.75 | 71.88 | 73.21 | 69.53 |
| FormatControl | 50.00 | 40.62 | 43.75 | 40.62 | 42.50 | 39.58 | 41.96 | 42.19 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 95.54 | 96.88 |

</details>

<details>
<summary>Held-out revisions per-seed results</summary>

### Seed 44

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 96.88 | 31.94 | 45.00 | 54.17 | 63.39 | 100.00 | 0.00 | 12.50 | 12.50 | 0/16 |
| Rolling Plain LwF | 87.50 | 100.00 | 100.00 | 100.00 | 66.67 | 46.25 | 58.33 | 64.29 | 100.00 | 0.00 | 25.00 | 12.50 | 0/16 |
| Dual-Anchor Plain LwF | 87.50 | 96.88 | 100.00 | 93.75 | 54.17 | 53.75 | 55.21 | 62.50 | 75.00 | 25.00 | 37.50 | 37.50 | 4/16 |
| 10%-Buffer Hybrid | 62.50 | 62.50 | 62.50 | 59.38 | 55.56 | 82.50 | 71.88 | 55.36 | 87.50 | 12.50 | 62.50 | 50.00 | 2/14 |
| Full CE Replay | 100.00 | 93.75 | 91.67 | 79.69 | 63.89 | 67.50 | 64.58 | 64.29 | 37.50 | 62.50 | 75.00 | 62.50 | 0/4 |
| Full Sleep Uniform KL | 87.50 | 78.12 | 85.42 | 79.69 | 63.89 | 73.75 | 67.71 | 64.29 | 37.50 | 62.50 | 75.00 | 68.75 | 0/4 |
| FormatControl | 50.00 | 53.12 | 56.25 | 54.69 | 52.78 | 55.00 | 52.08 | 51.79 | 56.25 | 43.75 | 62.50 | 50.00 | 0/9 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 95.31 | 43.06 | 56.25 | 60.42 | 75.00 | 100.00 | 0.00 | 37.50 | 62.50 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 96.88 | 72.22 | 55.00 | 57.29 | 61.61 | 93.75 | 6.25 | 31.25 | 12.50 | 1/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 96.88 | 86.11 | 40.00 | 48.96 | 53.57 | 100.00 | 0.00 | 0.00 | 0.00 | 0/16 |

### Seed 55

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 97.22 | 65.00 | 66.67 | 80.36 | 100.00 | 0.00 | 37.50 | 87.50 | 0/16 |
| Rolling Plain LwF | 75.00 | 75.00 | 75.00 | 92.19 | 50.00 | 50.00 | 56.25 | 67.86 | 100.00 | 0.00 | 25.00 | 25.00 | 0/14 |
| Dual-Anchor Plain LwF | 75.00 | 78.12 | 75.00 | 87.50 | 72.22 | 77.50 | 72.92 | 89.29 | 87.50 | 12.50 | 87.50 | 87.50 | 0/14 |
| 10%-Buffer Hybrid | 100.00 | 56.25 | 77.08 | 81.25 | 66.67 | 57.50 | 61.46 | 76.79 | 75.00 | 25.00 | 75.00 | 75.00 | 4/16 |
| Full CE Replay | 100.00 | 96.88 | 100.00 | 93.75 | 77.78 | 73.75 | 75.00 | 74.11 | 25.00 | 75.00 | 100.00 | 87.50 | 0/4 |
| Full Sleep Uniform KL | 62.50 | 78.12 | 75.00 | 75.00 | 80.56 | 68.75 | 72.92 | 70.54 | 25.00 | 75.00 | 100.00 | 81.25 | 2/6 |
| FormatControl | 37.50 | 43.75 | 43.75 | 46.88 | 47.22 | 43.75 | 40.62 | 44.64 | 43.75 | 56.25 | 43.75 | 43.75 | 0/7 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 77.50 | 70.83 | 83.04 | 100.00 | 0.00 | 68.75 | 100.00 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 91.67 | 92.50 | 95.83 | 96.43 | 87.50 | 12.50 | 100.00 | 100.00 | 2/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 56.94 | 57.50 | 75.00 | 82.14 | 100.00 | 0.00 | 25.00 | 87.50 | 0/16 |

### Seed 66

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 91.67 | 100.00 | 83.33 | 87.50 | 81.25 | 91.07 | 100.00 | 0.00 | 87.50 | 100.00 | 0/16 |
| Rolling Plain LwF | 100.00 | 87.50 | 85.42 | 90.62 | 87.50 | 65.00 | 68.75 | 60.71 | 100.00 | 0.00 | 12.50 | 25.00 | 0/16 |
| Dual-Anchor Plain LwF | 100.00 | 90.62 | 95.83 | 84.38 | 94.44 | 62.50 | 75.00 | 79.46 | 100.00 | 0.00 | 56.25 | 62.50 | 0/16 |
| 10%-Buffer Hybrid | 75.00 | 84.38 | 72.92 | 78.12 | 66.67 | 73.75 | 54.17 | 60.71 | 50.00 | 50.00 | 50.00 | 37.50 | 6/8 |
| Full CE Replay | 100.00 | 93.75 | 81.25 | 84.38 | 77.78 | 78.75 | 72.92 | 69.64 | 75.00 | 25.00 | 50.00 | 75.00 | 2/12 |
| Full Sleep Uniform KL | 100.00 | 87.50 | 87.50 | 78.12 | 75.00 | 75.00 | 70.83 | 67.86 | 62.50 | 37.50 | 62.50 | 75.00 | 0/8 |
| FormatControl | 75.00 | 56.25 | 54.17 | 54.69 | 48.61 | 53.75 | 48.96 | 49.11 | 43.75 | 56.25 | 43.75 | 62.50 | 0/7 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 93.06 | 73.75 | 75.00 | 78.57 | 100.00 | 0.00 | 87.50 | 62.50 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 70.00 | 70.83 | 76.79 | 100.00 | 0.00 | 100.00 | 37.50 | 0/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 94.44 | 65.00 | 69.79 | 67.86 | 87.50 | 12.50 | 25.00 | 50.00 | 2/16 |

### Seed 77

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 100.00 | 100.00 | 100.00 | 87.50 | 66.25 | 68.75 | 75.00 | 81.25 | 18.75 | 50.00 | 68.75 | 3/16 |
| Rolling Plain LwF | 100.00 | 90.62 | 95.83 | 90.62 | 77.78 | 67.50 | 79.17 | 75.00 | 62.50 | 37.50 | 75.00 | 75.00 | 6/16 |
| Dual-Anchor Plain LwF | 100.00 | 87.50 | 91.67 | 81.25 | 91.67 | 82.50 | 87.50 | 77.68 | 56.25 | 43.75 | 62.50 | 93.75 | 7/16 |
| 10%-Buffer Hybrid | 25.00 | 87.50 | 72.92 | 81.25 | 50.00 | 60.00 | 58.33 | 67.86 | 56.25 | 43.75 | 50.00 | 56.25 | 0/8 |
| Full CE Replay | 100.00 | 75.00 | 87.50 | 84.38 | 75.00 | 73.75 | 75.00 | 71.43 | 31.25 | 68.75 | 87.50 | 68.75 | 0/3 |
| Full Sleep Uniform KL | 87.50 | 78.12 | 91.67 | 84.38 | 63.89 | 70.00 | 79.17 | 76.79 | 31.25 | 68.75 | 87.50 | 75.00 | 0/2 |
| FormatControl | 50.00 | 50.00 | 50.00 | 50.00 | 51.39 | 51.25 | 51.04 | 51.79 | 56.25 | 43.75 | 50.00 | 50.00 | 0/8 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 96.88 | 54.17 | 57.50 | 67.71 | 76.79 | 87.50 | 12.50 | 43.75 | 68.75 | 2/16 |
| Selective Dual (A) | 100.00 | 100.00 | 95.83 | 100.00 | 56.94 | 60.00 | 60.42 | 75.00 | 100.00 | 0.00 | 37.50 | 62.50 | 0/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 72.22 | 58.75 | 77.08 | 89.29 | 100.00 | 0.00 | 62.50 | 100.00 | 0/16 |

### Seed 88

| Arm | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N8 revised latest | N8 obsolete | N8 S3 | N8 S4 | N8 reverted / learned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 100.00 | 93.75 | 95.83 | 96.88 | 69.44 | 68.75 | 79.17 | 79.46 | 100.00 | 0.00 | 37.50 | 81.25 | 0/16 |
| Rolling Plain LwF | 68.75 | 93.75 | 68.75 | 82.81 | 47.22 | 47.50 | 52.08 | 60.71 | 87.50 | 12.50 | 25.00 | 50.00 | 2/16 |
| Dual-Anchor Plain LwF | 68.75 | 93.75 | 58.33 | 78.12 | 61.11 | 46.25 | 52.08 | 59.82 | 75.00 | 25.00 | 37.50 | 37.50 | 4/16 |
| 10%-Buffer Hybrid | 75.00 | 62.50 | 62.50 | 62.50 | 72.22 | 75.00 | 58.33 | 55.36 | 50.00 | 50.00 | 50.00 | 50.00 | 8/16 |
| Full CE Replay | 93.75 | 100.00 | 95.83 | 87.50 | 63.89 | 62.50 | 64.58 | 58.04 | 25.00 | 75.00 | 75.00 | 62.50 | 5/7 |
| Full Sleep Uniform KL | 75.00 | 65.62 | 77.08 | 76.56 | 56.94 | 62.50 | 67.71 | 65.18 | 37.50 | 62.50 | 75.00 | 75.00 | 3/9 |
| FormatControl | 50.00 | 40.62 | 43.75 | 40.62 | 38.89 | 40.00 | 42.71 | 42.86 | 50.00 | 50.00 | 50.00 | 31.25 | 0/8 |
| Selective Rolling (B) | 100.00 | 100.00 | 100.00 | 100.00 | 72.22 | 53.75 | 64.58 | 70.54 | 100.00 | 0.00 | 68.75 | 25.00 | 0/16 |
| Selective Dual (A) | 100.00 | 100.00 | 100.00 | 100.00 | 56.94 | 53.75 | 63.54 | 68.75 | 100.00 | 0.00 | 50.00 | 31.25 | 0/16 |
| Selective 10%-Buffer Hybrid (D) | 100.00 | 100.00 | 100.00 | 100.00 | 73.61 | 53.75 | 67.71 | 76.79 | 75.00 | 25.00 | 50.00 | 62.50 | 4/16 |

</details>

## Reproduction

```sh
PYTHONPATH=./src python -m tmt.runtime.selective_lwf_8night dev --jobs 3 > dev.jsonl
PYTHONPATH=./src python -m tmt.runtime.selective_lwf_8night select --dev-results dev.jsonl
PYTHONPATH=./src python -m tmt.runtime.selective_lwf_8night held-out --jobs 5 > held-out.jsonl
PYTHONPATH=./src python -m pytest -q -p no:cacheprovider
```

The `held-out` command uses the committed masks and evaluates all five seeds on both tracks. The dev matrix contains 1,056 nightly results and held-out contains 800. All had 64 slow updates, and paired tracks matched through N4 apart from wall time. The 336 dev and 560 held-out baseline rows also matched the original base run on every benchmark field apart from wall time.

For standalone checkpoint parity on a dev seed, make a local checkpoint at N4 and resume it with the same seed, track, and arm. An uninterrupted run omits the boundary option. Compare N5–N8 records apart from wall time. The tests also compare final model weights, optimizer state, and runtime state. The frozen hybrid matched an uninterrupted run on the seed 11 revision track.

```sh
PYTHONPATH=./src python -m tmt.runtime.selective_lwf_8night frozen-dev --seed 11 --track revisions --arm 'Selective Rolling' --save-night4 night4.safetensors
PYTHONPATH=./src python -m tmt.runtime.selective_lwf_8night frozen-dev --seed 11 --track revisions --arm 'Selective Rolling' --resume night4.safetensors
```

### Full test suite

```text
........................................................................ [ 40%]
........................................................................ [ 81%]
................................                                         [100%]
176 passed in 261.15s (0:04:21)
```
