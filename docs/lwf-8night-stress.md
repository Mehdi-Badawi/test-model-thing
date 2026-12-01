# Eight-night Rolling Plain LwF stress test

This benchmark extends Wave 9 at `1371a3dfaa6fdf77cdaacb4613a09b418effe378`. Both tracks use dev seeds 11, 22, 33 and held-out seeds 44, 55, 66, 77, 88. Wave 9's frozen hybrid balance (`beta = 4`, `T = 0.5`) carries over. The benchmark uses local synthetic facts and zero LLM API calls.

## Where Rolling Plain LwF breaks

The held-out tracks match through N4 at 91.25% overall latest-value accuracy. Rolling drops to 65.83% when S1 is revised at N5 and bottoms out at 55.25% when S2 is revised at N6, 35.79 points below the paired disjoint result. At N6 it scores 96.25% on revised probes and 100.00% on the current night's facts. Recall is already down to 35.00% for S3 and 32.50% for S4, whose facts were never revised.

At N8, Rolling reaches 91.56% overall on disjoint scopes and 65.71% on revisions. All five held-out seeds score lower with revisions. On that track, S3 and S4 remain its weakest cohorts at 32.50% and 37.50%, while S7 and S8 reach 100.00% and 98.75%. Rolling answers 90.00% of revised probes with the latest value and 10.00% with the obsolete value. It reverts on eight of the 78 probes it answered correctly at the revision boundary. Seed 77 accounts for six of the eight obsolete predictions at N8. Dev seeds show the same N6 trough, falling from 90.97% on disjoint scopes to 59.58% with revisions while scoring 97.92% on revised probes.

Online leads held-out N8 overall accuracy on both tracks. On revisions it scores 77.86% overall and 96.25% on revised probes. Dual anchoring raises Rolling's overall revision-track accuracy to 73.75% while raising obsolete predictions to 21.25%. Both full replay arms protect S3 and S4 better than Rolling and favor obsolete values on 61.25% of revised probes. FormatControl reaches 99.88% format confidence on the revision track with 48.04% overall factual accuracy.

## Protocol

- For each seed, one shared model and optimizer start from Wave 9 pretraining on eight calibration facts in scope A (160 slow updates). The eight measured nights each take exactly 64 slow optimizer updates, for 512 per arm per track. S1–S8 map to the single-token scopes B–I. Calibration facts sit outside the eight scored sessions.
- The disjoint track draws eight unique subjects per night and balances the two values. The revisions track shares the disjoint track's data through N4. On N5 and N6, four of the eight entries are replaced by true revisions from S1 and S2 respectively. The scope, subject, and delimiters stay the same and the binary value flips. The other four entries introduce facts in S5 or S6. N7 and N8 use the same arrivals on both tracks. This keeps the update budget fixed and leaves 64 distinct facts on the disjoint track and 56 on the revision track at N8.
- Online trains on current examples with cross-entropy (CE). Rolling and Origin Plain LwF add unit-weight, unit-temperature KL against the pre-night and pre-N1 slow weights respectively. Dual Plain LwF averages those two KL losses with the same total weight. Hybrid uses 58 current wake episodes and six prior reservoir episodes each night, CE plus wake-teacher KL at weight 0.5, and `beta × T²` times the mean softened KL against the two anchors. Its reservoir rolls forward after sleep.
- Full CE Replay and Full Sleep Uniform KL retain a 64-episode uniform reservoir across nights. Sleep adds wake-teacher KL at weight 0.5 and arrival KL at weight 0.25. FormatControl has the same wake exposure and updates only on the frozen calibration reservoir every night, using the full Sleep KL objective. Full and capped reservoirs start with calibration episodes.
- Prior-buffer bytes count the boundary payload before current wake, including packed tokens and both FP16 logit rows. Each episode is 1,052 B, so six episodes occupy 6,312 B (9.375% of a full 67,328 B). Anchor bytes count frozen slow-weight tensors used that night. The dual-anchor arms share one identical snapshot at N1 (26,420 B) and use two snapshots on N2–N8 (52,840 B). Payload counts exclude transient wake buffers, fast weights, allocator overhead, and current slow weights and optimizer state.
- Factual scoring compares the two label logits using two wrapped prompt variants per fact. The wrapper is exclusive to factual scoring. S1–S8 recall groups facts by their introduction night and uses their latest value at the scoring boundary. Revised facts stay in S1 and S2. S5 and S6 therefore contain four newly introduced facts apiece on the revision track. Prior is the mean of earlier cohort accuracies. Current scores the eight facts presented that night, including revisions. Latest weights each seen prompt equally. Format is the mean period probability on unwrapped colon prompts with the latest answer supplied.
- Revised latest and obsolete are the fractions of revised probes favoring the current or superseded value. Ties count toward neither. Conditional reversal is the fraction of probes answered correctly at their revision boundary which later favor the obsolete value. The report pools its numerator and denominator across a seed group. Eight revised probes appear at N5 and 16 are active from N6 onward per seed.
- Timed work includes boundary setup, wake, slow updates, and retention for the next night. It excludes shared pretraining, model copying, and scoring. Seed groups and shards ran concurrently alongside other local work. Wall seconds reflect that shared CPU load.

To reproduce, run the benchmark and test suite with TMT and its test dependencies installed.

```bash
python -m tmt.runtime.lwf_8night_stress dev
python -m tmt.runtime.lwf_8night_stress held-out
python -m pytest -q -p no:cacheprovider
```

The benchmark CLI emits one JSON row per seed and track. It starts a fresh run for each invocation. The checkpoint parity test saves Rolling Plain LwF after N4 and checks exact parameters, optimizer state, runtime state, and metrics through N8 against the uninterrupted path.

## N8 results

Percentages and wall seconds are mean ± sample standard deviation across seeds. Conditional reversal is pooled. An em dash marks a metric with no applicable probes.

| Arm | Prior B, N1–N8 | Anchor B, N1 | Anchor B, N2–N8 |
| --- | ---: | ---: | ---: |
| Online | 0 | 0 | 0 |
| Rolling Plain LwF | 0 | 26,420 | 26,420 |
| Origin-Anchored Plain LwF | 0 | 26,420 | 26,420 |
| Dual-Anchor Plain LwF | 0 | 26,420 | 52,840 |
| 10%-Buffer Hybrid LwF-Sleep | 6,312 | 26,420 | 52,840 |
| Full CE Replay | 67,328 | 0 | 0 |
| Full Sleep Uniform KL | 67,328 | 0 | 0 |
| FormatControl | 67,328 | 0 | 0 |

### Dev · Disjoint

| Arm | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | N8 wall s | N1–N8 wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 98.21 ± 1.79 | 100.00 ± 0.00 | 98.44 ± 1.56 | — | — | — | 99.80 ± 0.16 | 0.619 ± 0.393 | 5.333 ± 3.552 |
| Rolling Plain LwF | 90.77 ± 2.25 | 100.00 ± 0.00 | 91.93 ± 1.97 | — | — | — | 99.73 ± 0.11 | 1.878 ± 1.132 | 14.623 ± 8.506 |
| Origin-Anchored Plain LwF | 66.96 ± 14.37 | 89.58 ± 13.01 | 69.79 ± 13.98 | — | — | — | 99.68 ± 0.23 | 2.024 ± 1.441 | 15.020 ± 9.719 |
| Dual-Anchor Plain LwF | 81.85 ± 11.31 | 95.83 ± 7.22 | 83.59 ± 9.79 | — | — | — | 99.54 ± 0.26 | 2.255 ± 1.288 | 18.225 ± 10.310 |
| 10%-Buffer Hybrid LwF-Sleep | 61.90 ± 23.78 | 75.00 ± 0.00 | 63.54 ± 20.81 | — | — | — | 95.08 ± 6.74 | 3.137 ± 2.094 | 24.489 ± 14.193 |
| Full CE Replay | 80.95 ± 4.58 | 58.33 ± 14.43 | 78.13 ± 5.47 | — | — | — | 99.89 ± 0.05 | 1.285 ± 0.775 | 10.892 ± 6.499 |
| Full Sleep Uniform KL | 78.57 ± 4.72 | 47.92 ± 28.18 | 74.74 ± 7.09 | — | — | — | 99.15 ± 0.46 | 2.488 ± 1.715 | 19.079 ± 13.017 |
| FormatControl | 46.13 ± 4.49 | 50.00 ± 6.25 | 46.61 ± 3.52 | — | — | — | 99.95 ± 0.08 | 2.430 ± 2.064 | 19.631 ± 15.094 |

Recall by introduction session at N8 (%)

| Arm | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 87.50 ± 12.50 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Rolling Plain LwF | 66.67 ± 19.09 | 87.50 ± 6.25 | 81.25 ± 16.54 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Origin-Anchored Plain LwF | 64.58 ± 15.73 | 58.33 ± 9.55 | 56.25 ± 28.64 | 68.75 ± 16.54 | 70.83 ± 26.02 | 81.25 ± 6.25 | 68.75 ± 16.54 | 89.58 ± 13.01 |
| Dual-Anchor Plain LwF | 60.42 ± 9.55 | 77.08 ± 13.01 | 77.08 ± 13.01 | 83.33 ± 19.09 | 89.58 ± 13.01 | 89.58 ± 9.55 | 95.83 ± 7.22 | 95.83 ± 7.22 |
| 10%-Buffer Hybrid LwF-Sleep | 62.50 ± 12.50 | 50.00 ± 25.00 | 62.50 ± 21.65 | 54.17 ± 36.08 | 70.83 ± 25.26 | 66.67 ± 32.07 | 66.67 ± 26.02 | 75.00 ± 0.00 |
| Full CE Replay | 87.50 ± 12.50 | 93.75 ± 10.83 | 85.42 ± 3.61 | 89.58 ± 3.61 | 81.25 ± 16.54 | 68.75 ± 6.25 | 60.42 ± 9.55 | 58.33 ± 14.43 |
| Full Sleep Uniform KL | 91.67 ± 7.22 | 89.58 ± 13.01 | 87.50 ± 0.00 | 89.58 ± 3.61 | 70.83 ± 26.02 | 64.58 ± 3.61 | 56.25 ± 6.25 | 47.92 ± 28.18 |
| FormatControl | 47.92 ± 3.61 | 50.00 ± 18.75 | 43.75 ± 18.75 | 52.08 ± 3.61 | 35.42 ± 13.01 | 37.50 ± 10.83 | 56.25 ± 10.83 | 50.00 ± 6.25 |

### Dev · Revisions

| Arm | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | N8 wall s | N1–N8 wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 68.15 ± 12.64 | 100.00 ± 0.00 | 69.64 ± 11.61 | 95.83 ± 7.22 | 4.17 ± 7.22 | 4.17% (2/48) | 99.91 ± 0.13 | 0.659 ± 0.429 | 5.375 ± 3.551 |
| Rolling Plain LwF | 71.73 ± 14.24 | 100.00 ± 0.00 | 72.92 ± 13.84 | 91.67 ± 7.22 | 8.33 ± 7.22 | 8.33% (4/48) | 99.77 ± 0.09 | 2.218 ± 1.653 | 15.052 ± 9.768 |
| Origin-Anchored Plain LwF | 69.64 ± 12.50 | 91.67 ± 7.22 | 71.13 ± 11.23 | 87.50 ± 21.65 | 12.50 ± 21.65 | 10.64% (5/47) | 99.75 ± 0.17 | 2.079 ± 1.563 | 18.194 ± 13.873 |
| Dual-Anchor Plain LwF | 66.37 ± 1.03 | 97.92 ± 3.61 | 69.94 ± 1.36 | 91.67 ± 9.55 | 8.33 ± 9.55 | 8.33% (4/48) | 99.67 ± 0.13 | 2.469 ± 1.355 | 17.460 ± 11.050 |
| 10%-Buffer Hybrid LwF-Sleep | 64.29 ± 11.81 | 83.33 ± 7.22 | 66.67 ± 10.35 | 62.50 ± 12.50 | 37.50 ± 12.50 | 22.22% (8/36) | 96.15 ± 5.66 | 3.400 ± 2.261 | 27.192 ± 18.353 |
| Full CE Replay | 68.45 ± 4.92 | 50.00 ± 16.54 | 66.37 ± 4.92 | 31.25 ± 6.25 | 68.75 ± 6.25 | 43.75% (7/16) | 99.88 ± 0.05 | 1.298 ± 0.765 | 11.417 ± 6.991 |
| Full Sleep Uniform KL | 70.83 ± 3.61 | 60.42 ± 15.73 | 70.83 ± 4.49 | 37.50 ± 0.00 | 62.50 ± 0.00 | 42.86% (6/14) | 99.08 ± 0.71 | 2.014 ± 1.111 | 16.536 ± 8.623 |
| FormatControl | 51.79 ± 3.89 | 50.00 ± 6.25 | 52.98 ± 3.38 | 64.58 ± 14.43 | 35.42 ± 14.43 | 0.00% (0/31) | 99.95 ± 0.08 | 2.408 ± 1.731 | 19.090 ± 11.635 |

Recall by introduction session at N8 (%)

| Arm | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 54.17 ± 7.22 | 58.33 ± 7.22 | 37.50 ± 33.07 | 47.92 ± 44.34 | 79.17 ± 19.09 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Rolling Plain LwF | 66.67 ± 19.09 | 58.33 ± 7.22 | 43.75 ± 27.24 | 50.00 ± 45.07 | 83.33 ± 14.43 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Origin-Anchored Plain LwF | 68.75 ± 10.83 | 64.58 ± 15.73 | 58.33 ± 14.43 | 54.17 ± 19.09 | 79.17 ± 26.02 | 83.33 ± 14.43 | 79.17 ± 19.09 | 91.67 ± 7.22 |
| Dual-Anchor Plain LwF | 64.58 ± 3.61 | 66.67 ± 9.55 | 37.50 ± 27.24 | 54.17 ± 13.01 | 45.83 ± 7.22 | 100.00 ± 0.00 | 95.83 ± 7.22 | 97.92 ± 3.61 |
| 10%-Buffer Hybrid LwF-Sleep | 60.42 ± 9.55 | 58.33 ± 14.43 | 62.50 ± 21.65 | 58.33 ± 21.95 | 58.33 ± 14.43 | 75.00 ± 25.00 | 77.08 ± 21.95 | 83.33 ± 7.22 |
| Full CE Replay | 54.17 ± 14.43 | 60.42 ± 9.55 | 85.42 ± 3.61 | 91.67 ± 7.22 | 66.67 ± 28.87 | 62.50 ± 12.50 | 58.33 ± 3.61 | 50.00 ± 16.54 |
| Full Sleep Uniform KL | 62.50 ± 12.50 | 66.67 ± 14.43 | 91.67 ± 7.22 | 87.50 ± 0.00 | 62.50 ± 21.65 | 58.33 ± 14.43 | 66.67 ± 3.61 | 60.42 ± 15.73 |
| FormatControl | 64.58 ± 13.01 | 62.50 ± 6.25 | 43.75 ± 18.75 | 52.08 ± 3.61 | 37.50 ± 12.50 | 45.83 ± 7.22 | 56.25 ± 10.83 | 50.00 ± 6.25 |

### Held-out · Disjoint

| Arm | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | N8 wall s | N1–N8 wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 97.32 ± 5.05 | 100.00 ± 0.00 | 97.66 ± 4.42 | — | — | — | 99.92 ± 0.08 | 0.724 ± 0.378 | 5.780 ± 2.887 |
| Rolling Plain LwF | 90.36 ± 10.13 | 100.00 ± 0.00 | 91.56 ± 8.86 | — | — | — | 99.83 ± 0.18 | 1.986 ± 1.072 | 15.778 ± 8.997 |
| Origin-Anchored Plain LwF | 74.64 ± 21.22 | 82.50 ± 24.37 | 75.63 ± 21.47 | — | — | — | 99.66 ± 0.36 | 1.752 ± 0.861 | 14.643 ± 6.312 |
| Dual-Anchor Plain LwF | 85.71 ± 9.57 | 100.00 ± 0.00 | 87.50 ± 8.38 | — | — | — | 99.68 ± 0.21 | 2.413 ± 1.016 | 17.501 ± 7.903 |
| 10%-Buffer Hybrid LwF-Sleep | 67.50 ± 8.05 | 87.50 ± 8.84 | 70.00 ± 6.60 | — | — | — | 98.56 ± 1.46 | 2.864 ± 1.014 | 22.705 ± 10.211 |
| Full CE Replay | 80.00 ± 5.00 | 63.75 ± 28.09 | 77.97 ± 6.75 | — | — | — | 99.94 ± 0.04 | 1.136 ± 0.514 | 9.594 ± 3.963 |
| Full Sleep Uniform KL | 76.79 ± 5.21 | 58.75 ± 21.47 | 74.53 ± 6.98 | — | — | — | 99.73 ± 0.27 | 1.818 ± 0.925 | 14.610 ± 7.365 |
| FormatControl | 49.29 ± 4.48 | 52.50 ± 9.48 | 49.69 ± 4.26 | — | — | — | 99.87 ± 0.18 | 2.034 ± 1.226 | 15.796 ± 8.547 |

Recall by introduction session at N8 (%)

| Arm | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 87.50 ± 27.95 | 97.50 ± 5.59 | 97.50 ± 5.59 | 98.75 ± 2.80 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Rolling Plain LwF | 75.00 ± 23.39 | 82.50 ± 16.77 | 88.75 ± 15.56 | 93.75 ± 10.83 | 96.25 ± 8.39 | 96.25 ± 8.39 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Origin-Anchored Plain LwF | 73.75 ± 23.55 | 75.00 ± 25.00 | 67.50 ± 14.92 | 71.25 ± 24.04 | 75.00 ± 25.00 | 77.50 ± 18.01 | 82.50 ± 24.37 | 82.50 ± 24.37 |
| Dual-Anchor Plain LwF | 71.25 ± 28.50 | 73.75 ± 14.25 | 75.00 ± 17.12 | 95.00 ± 11.18 | 92.50 ± 6.85 | 95.00 ± 11.18 | 97.50 ± 5.59 | 100.00 ± 0.00 |
| 10%-Buffer Hybrid LwF-Sleep | 70.00 ± 18.96 | 72.50 ± 22.36 | 46.25 ± 16.30 | 55.00 ± 6.85 | 82.50 ± 8.15 | 76.25 ± 17.90 | 70.00 ± 8.15 | 87.50 ± 8.84 |
| Full CE Replay | 97.50 ± 5.59 | 93.75 ± 13.98 | 82.50 ± 14.25 | 73.75 ± 14.25 | 77.50 ± 20.06 | 77.50 ± 9.48 | 57.50 ± 6.85 | 63.75 ± 28.09 |
| Full Sleep Uniform KL | 82.50 ± 14.25 | 87.50 ± 15.31 | 82.50 ± 20.92 | 71.25 ± 15.05 | 78.75 ± 10.46 | 71.25 ± 21.47 | 63.75 ± 14.25 | 58.75 ± 21.47 |
| FormatControl | 53.75 ± 16.30 | 43.75 ± 9.88 | 50.00 ± 7.65 | 47.50 ± 11.35 | 62.50 ± 14.66 | 47.50 ± 13.69 | 40.00 ± 12.96 | 52.50 ± 9.48 |

### Held-out · Revisions

| Arm | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | N8 wall s | N1–N8 wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 77.14 ± 10.39 | 100.00 ± 0.00 | 77.86 ± 10.01 | 96.25 ± 8.39 | 3.75 ± 8.39 | 3.75% (3/80) | 99.93 ± 0.06 | 0.608 ± 0.332 | 5.325 ± 3.122 |
| Rolling Plain LwF | 63.21 ± 7.10 | 98.75 ± 2.80 | 65.71 ± 5.98 | 90.00 ± 16.30 | 10.00 ± 16.30 | 10.26% (8/78) | 99.78 ± 0.22 | 1.832 ± 1.492 | 14.503 ± 10.737 |
| Origin-Anchored Plain LwF | 67.32 ± 13.42 | 85.00 ± 20.54 | 68.93 ± 12.73 | 68.75 ± 20.73 | 31.25 ± 20.73 | 21.43% (15/70) | 99.72 ± 0.38 | 1.596 ± 0.883 | 13.069 ± 8.176 |
| Dual-Anchor Plain LwF | 70.89 ± 14.42 | 100.00 ± 0.00 | 73.75 ± 12.35 | 78.75 ± 16.30 | 21.25 ± 16.30 | 19.23% (15/78) | 99.70 ± 0.30 | 2.534 ± 1.946 | 17.281 ± 11.398 |
| 10%-Buffer Hybrid LwF-Sleep | 61.07 ± 9.73 | 82.50 ± 18.96 | 63.21 ± 9.16 | 63.75 ± 16.77 | 36.25 ± 16.77 | 32.26% (20/62) | 98.54 ± 1.26 | 2.474 ± 1.328 | 21.834 ± 13.200 |
| Full CE Replay | 69.64 ± 5.92 | 61.25 ± 17.90 | 67.50 ± 6.40 | 38.75 ± 20.92 | 61.25 ± 20.92 | 23.33% (7/30) | 99.95 ± 0.04 | 0.995 ± 0.574 | 8.781 ± 5.004 |
| Full Sleep Uniform KL | 70.00 ± 5.45 | 65.00 ± 15.69 | 68.93 ± 5.03 | 38.75 ± 14.25 | 61.25 ± 14.25 | 17.24% (5/29) | 99.78 ± 0.21 | 1.816 ± 1.337 | 14.757 ± 11.708 |
| FormatControl | 47.50 ± 5.14 | 52.50 ± 9.48 | 48.04 ± 4.11 | 50.00 ± 6.25 | 50.00 ± 6.25 | 0.00% (0/39) | 99.88 ± 0.18 | 1.533 ± 0.842 | 13.174 ± 8.130 |

Recall by introduction session at N8 (%)

| Arm | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 65.00 ± 5.59 | 70.00 ± 8.15 | 45.00 ± 27.39 | 70.00 ± 34.06 | 90.00 ± 22.36 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| Rolling Plain LwF | 57.50 ± 6.85 | 52.50 ± 10.46 | 32.50 ± 24.37 | 37.50 ± 25.00 | 70.00 ± 32.60 | 92.50 ± 16.77 | 100.00 ± 0.00 | 98.75 ± 2.80 |
| Origin-Anchored Plain LwF | 62.50 ± 21.65 | 62.50 ± 12.50 | 60.00 ± 16.30 | 58.75 ± 27.81 | 72.50 ± 22.36 | 75.00 ± 17.68 | 80.00 ± 18.96 | 85.00 ± 20.54 |
| Dual-Anchor Plain LwF | 53.75 ± 21.47 | 70.00 ± 11.18 | 56.25 ± 20.73 | 63.75 ± 26.66 | 72.50 ± 18.54 | 87.50 ± 12.50 | 92.50 ± 6.85 | 100.00 ± 0.00 |
| 10%-Buffer Hybrid LwF-Sleep | 55.00 ± 11.18 | 56.25 ± 10.83 | 57.50 ± 11.18 | 53.75 ± 13.69 | 70.00 ± 20.92 | 65.00 ± 22.36 | 70.00 ± 18.96 | 82.50 ± 18.96 |
| Full CE Replay | 60.00 ± 10.46 | 73.75 ± 9.27 | 77.50 ± 18.54 | 71.25 ± 10.46 | 77.50 ± 25.62 | 75.00 ± 17.68 | 52.50 ± 16.30 | 61.25 ± 17.90 |
| Full Sleep Uniform KL | 56.25 ± 15.31 | 70.00 ± 11.18 | 80.00 ± 14.25 | 75.00 ± 4.42 | 75.00 ± 17.68 | 70.00 ± 32.60 | 63.75 ± 19.96 | 65.00 ± 15.69 |
| FormatControl | 41.25 ± 10.46 | 56.25 ± 9.88 | 50.00 ± 7.65 | 47.50 ± 11.35 | 57.50 ± 14.25 | 40.00 ± 13.69 | 40.00 ± 12.96 | 52.50 ± 9.48 |

## Night-by-night results

<details>
<summary>Dev · Disjoint</summary>

| Arm | Night | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | N1 | — | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — | — | 99.95 ± 0.04 | 0.698 ± 0.501 |
| Online | N2 | 85.42 ± 25.26 | 100.00 ± 0.00 | 92.71 ± 12.63 | — | — | — | 99.96 ± 0.02 | 0.669 ± 0.481 |
| Online | N3 | 86.46 ± 18.31 | 100.00 ± 0.00 | 90.97 ± 12.21 | — | — | — | 99.89 ± 0.11 | 0.754 ± 0.509 |
| Online | N4 | 93.75 ± 10.83 | 100.00 ± 0.00 | 95.31 ± 8.12 | — | — | — | 99.92 ± 0.06 | 0.665 ± 0.445 |
| Online | N5 | 94.79 ± 1.80 | 100.00 ± 0.00 | 95.83 ± 1.44 | — | — | — | 99.80 ± 0.12 | 0.599 ± 0.393 |
| Online | N6 | 97.08 ± 3.15 | 100.00 ± 0.00 | 97.57 ± 2.62 | — | — | — | 99.89 ± 0.09 | 0.668 ± 0.402 |
| Online | N7 | 97.22 ± 4.81 | 100.00 ± 0.00 | 97.62 ± 4.12 | — | — | — | 99.86 ± 0.05 | 0.660 ± 0.440 |
| Online | N8 | 98.21 ± 1.79 | 100.00 ± 0.00 | 98.44 ± 1.56 | — | — | — | 99.80 ± 0.16 | 0.619 ± 0.393 |
| Rolling Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 1.808 ± 1.038 |
| Rolling Plain LwF | N2 | 83.33 ± 7.22 | 95.83 ± 7.22 | 89.58 ± 3.61 | — | — | — | 99.46 ± 0.49 | 1.739 ± 1.051 |
| Rolling Plain LwF | N3 | 86.46 ± 6.51 | 100.00 ± 0.00 | 90.97 ± 4.34 | — | — | — | 99.53 ± 0.38 | 1.886 ± 1.119 |
| Rolling Plain LwF | N4 | 86.81 ± 8.42 | 100.00 ± 0.00 | 90.10 ± 6.31 | — | — | — | 99.60 ± 0.22 | 2.017 ± 1.179 |
| Rolling Plain LwF | N5 | 93.23 ± 7.05 | 100.00 ± 0.00 | 94.58 ± 5.64 | — | — | — | 99.73 ± 0.13 | 1.824 ± 1.056 |
| Rolling Plain LwF | N6 | 89.17 ± 13.37 | 100.00 ± 0.00 | 90.97 ± 11.14 | — | — | — | 99.70 ± 0.14 | 1.754 ± 0.996 |
| Rolling Plain LwF | N7 | 89.58 ± 9.08 | 100.00 ± 0.00 | 91.07 ± 7.78 | — | — | — | 99.70 ± 0.14 | 1.717 ± 0.976 |
| Rolling Plain LwF | N8 | 90.77 ± 2.25 | 100.00 ± 0.00 | 91.93 ± 1.97 | — | — | — | 99.73 ± 0.11 | 1.878 ± 1.132 |
| Origin-Anchored Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 2.039 ± 1.439 |
| Origin-Anchored Plain LwF | N2 | 66.67 ± 19.09 | 79.17 ± 26.02 | 72.92 ± 20.09 | — | — | — | 98.95 ± 0.38 | 1.791 ± 1.087 |
| Origin-Anchored Plain LwF | N3 | 77.08 ± 23.66 | 72.92 ± 13.01 | 75.69 ± 18.67 | — | — | — | 99.48 ± 0.28 | 1.703 ± 1.047 |
| Origin-Anchored Plain LwF | N4 | 69.44 ± 12.73 | 79.17 ± 19.09 | 71.88 ± 13.62 | — | — | — | 98.93 ± 0.94 | 1.773 ± 1.162 |
| Origin-Anchored Plain LwF | N5 | 71.35 ± 13.29 | 93.75 ± 6.25 | 75.83 ± 9.46 | — | — | — | 99.64 ± 0.11 | 1.656 ± 1.066 |
| Origin-Anchored Plain LwF | N6 | 70.83 ± 18.43 | 79.17 ± 14.43 | 72.22 ± 14.78 | — | — | — | 99.72 ± 0.07 | 2.007 ± 1.257 |
| Origin-Anchored Plain LwF | N7 | 65.28 ± 19.36 | 83.33 ± 7.22 | 67.86 ± 17.22 | — | — | — | 99.47 ± 0.54 | 2.027 ± 1.286 |
| Origin-Anchored Plain LwF | N8 | 66.96 ± 14.37 | 89.58 ± 13.01 | 69.79 ± 13.98 | — | — | — | 99.68 ± 0.23 | 2.024 ± 1.441 |
| Dual-Anchor Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 1.741 ± 1.051 |
| Dual-Anchor Plain LwF | N2 | 83.33 ± 19.09 | 91.67 ± 14.43 | 87.50 ± 6.25 | — | — | — | 99.14 ± 0.38 | 2.408 ± 1.465 |
| Dual-Anchor Plain LwF | N3 | 83.33 ± 7.86 | 95.83 ± 3.61 | 87.50 ± 4.17 | — | — | — | 99.50 ± 0.32 | 2.406 ± 1.368 |
| Dual-Anchor Plain LwF | N4 | 85.42 ± 5.51 | 100.00 ± 0.00 | 89.06 ± 4.13 | — | — | — | 99.50 ± 0.20 | 2.355 ± 1.302 |
| Dual-Anchor Plain LwF | N5 | 82.29 ± 3.25 | 89.58 ± 9.55 | 83.75 ± 4.51 | — | — | — | 99.69 ± 0.05 | 2.343 ± 1.320 |
| Dual-Anchor Plain LwF | N6 | 87.92 ± 3.61 | 95.83 ± 7.22 | 89.24 ± 4.21 | — | — | — | 99.63 ± 0.21 | 2.361 ± 1.376 |
| Dual-Anchor Plain LwF | N7 | 88.54 ± 5.21 | 100.00 ± 0.00 | 90.18 ± 4.46 | — | — | — | 99.67 ± 0.13 | 2.357 ± 1.380 |
| Dual-Anchor Plain LwF | N8 | 81.85 ± 11.31 | 95.83 ± 7.22 | 83.59 ± 9.79 | — | — | — | 99.54 ± 0.26 | 2.255 ± 1.288 |
| 10%-Buffer Hybrid LwF-Sleep | N1 | — | 62.50 ± 12.50 | 62.50 ± 12.50 | — | — | — | 99.04 ± 0.75 | 2.989 ± 1.605 |
| 10%-Buffer Hybrid LwF-Sleep | N2 | 72.92 ± 18.04 | 77.08 ± 13.01 | 75.00 ± 12.50 | — | — | — | 94.96 ± 5.23 | 2.751 ± 1.455 |
| 10%-Buffer Hybrid LwF-Sleep | N3 | 62.50 ± 16.54 | 81.25 ± 27.24 | 68.75 ± 18.75 | — | — | — | 98.60 ± 0.88 | 3.054 ± 1.808 |
| 10%-Buffer Hybrid LwF-Sleep | N4 | 63.19 ± 16.18 | 75.00 ± 21.65 | 66.15 ± 16.41 | — | — | — | 98.70 ± 0.72 | 2.962 ± 1.658 |
| 10%-Buffer Hybrid LwF-Sleep | N5 | 66.67 ± 13.29 | 91.67 ± 14.43 | 71.67 ± 13.25 | — | — | — | 97.47 ± 2.16 | 3.355 ± 1.983 |
| 10%-Buffer Hybrid LwF-Sleep | N6 | 72.92 ± 11.34 | 93.75 ± 10.83 | 76.39 ± 8.98 | — | — | — | 99.24 ± 0.16 | 3.144 ± 1.840 |
| 10%-Buffer Hybrid LwF-Sleep | N7 | 64.24 ± 12.94 | 68.75 ± 10.83 | 64.88 ± 11.89 | — | — | — | 98.02 ± 2.06 | 3.096 ± 1.941 |
| 10%-Buffer Hybrid LwF-Sleep | N8 | 61.90 ± 23.78 | 75.00 ± 0.00 | 63.54 ± 20.81 | — | — | — | 95.08 ± 6.74 | 3.137 ± 2.094 |
| Full CE Replay | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 97.32 ± 4.62 | 1.724 ± 1.154 |
| Full CE Replay | N2 | 89.58 ± 9.55 | 87.50 ± 10.83 | 88.54 ± 1.80 | — | — | — | 99.76 ± 0.15 | 1.314 ± 0.779 |
| Full CE Replay | N3 | 86.46 ± 10.05 | 83.33 ± 7.22 | 85.42 ± 5.51 | — | — | — | 98.98 ± 1.53 | 1.467 ± 0.881 |
| Full CE Replay | N4 | 86.81 ± 1.20 | 79.17 ± 3.61 | 84.90 ± 0.90 | — | — | — | 99.90 ± 0.07 | 1.117 ± 0.648 |
| Full CE Replay | N5 | 82.81 ± 1.56 | 68.75 ± 16.54 | 80.00 ± 4.33 | — | — | — | 99.89 ± 0.06 | 1.394 ± 0.828 |
| Full CE Replay | N6 | 84.58 ± 0.72 | 64.58 ± 3.61 | 81.25 ± 0.00 | — | — | — | 99.86 ± 0.18 | 1.292 ± 0.784 |
| Full CE Replay | N7 | 80.90 ± 0.60 | 54.17 ± 7.22 | 77.08 ± 1.36 | — | — | — | 99.92 ± 0.08 | 1.298 ± 0.742 |
| Full CE Replay | N8 | 80.95 ± 4.58 | 58.33 ± 14.43 | 78.13 ± 5.47 | — | — | — | 99.89 ± 0.05 | 1.285 ± 0.775 |
| Full Sleep Uniform KL | N1 | — | 79.17 ± 14.43 | 79.17 ± 14.43 | — | — | — | 99.72 ± 0.21 | 3.136 ± 2.100 |
| Full Sleep Uniform KL | N2 | 87.50 ± 12.50 | 83.33 ± 7.22 | 85.42 ± 9.55 | — | — | — | 98.40 ± 2.21 | 2.354 ± 1.592 |
| Full Sleep Uniform KL | N3 | 89.58 ± 3.61 | 79.17 ± 7.22 | 86.11 ± 2.41 | — | — | — | 98.18 ± 2.12 | 2.249 ± 1.416 |
| Full Sleep Uniform KL | N4 | 88.19 ± 1.20 | 79.17 ± 7.22 | 85.94 ± 1.56 | — | — | — | 98.17 ± 2.74 | 2.151 ± 1.362 |
| Full Sleep Uniform KL | N5 | 86.46 ± 1.80 | 58.33 ± 31.46 | 80.83 ± 6.29 | — | — | — | 97.85 ± 3.13 | 2.301 ± 1.636 |
| Full Sleep Uniform KL | N6 | 81.67 ± 3.82 | 64.58 ± 9.55 | 78.82 ± 1.59 | — | — | — | 98.52 ± 1.61 | 2.132 ± 1.508 |
| Full Sleep Uniform KL | N7 | 79.51 ± 3.35 | 60.42 ± 9.55 | 76.79 ± 3.57 | — | — | — | 99.17 ± 0.48 | 2.267 ± 1.740 |
| Full Sleep Uniform KL | N8 | 78.57 ± 4.72 | 47.92 ± 28.18 | 74.74 ± 7.09 | — | — | — | 99.15 ± 0.46 | 2.488 ± 1.715 |
| FormatControl | N1 | — | 47.92 ± 3.61 | 47.92 ± 3.61 | — | — | — | 99.98 ± 0.03 | 2.835 ± 2.207 |
| FormatControl | N2 | 47.92 ± 3.61 | 50.00 ± 18.75 | 48.96 ± 10.97 | — | — | — | 99.98 ± 0.02 | 2.402 ± 1.746 |
| FormatControl | N3 | 47.92 ± 10.97 | 43.75 ± 18.75 | 46.53 ± 6.36 | — | — | — | 99.98 ± 0.03 | 2.352 ± 1.676 |
| FormatControl | N4 | 46.53 ± 6.36 | 54.17 ± 7.22 | 48.44 ± 3.13 | — | — | — | 99.95 ± 0.07 | 2.478 ± 1.860 |
| FormatControl | N5 | 48.44 ± 3.13 | 35.42 ± 13.01 | 45.83 ± 1.91 | — | — | — | 99.95 ± 0.07 | 2.422 ± 1.852 |
| FormatControl | N6 | 45.83 ± 1.91 | 37.50 ± 10.83 | 44.44 ± 3.35 | — | — | — | 99.95 ± 0.07 | 2.416 ± 1.917 |
| FormatControl | N7 | 44.79 ± 3.76 | 56.25 ± 10.83 | 46.43 ± 4.46 | — | — | — | 99.95 ± 0.08 | 2.296 ± 1.791 |
| FormatControl | N8 | 46.13 ± 4.49 | 50.00 ± 6.25 | 46.61 ± 3.52 | — | — | — | 99.95 ± 0.08 | 2.430 ± 2.064 |

</details>

<details>
<summary>Dev · Revisions</summary>

| Arm | Night | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | N1 | — | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — | — | 99.95 ± 0.04 | 0.650 ± 0.421 |
| Online | N2 | 85.42 ± 25.26 | 100.00 ± 0.00 | 92.71 ± 12.63 | — | — | — | 99.96 ± 0.02 | 0.649 ± 0.434 |
| Online | N3 | 86.46 ± 18.31 | 100.00 ± 0.00 | 90.97 ± 12.21 | — | — | — | 99.89 ± 0.11 | 0.771 ± 0.508 |
| Online | N4 | 93.75 ± 10.83 | 100.00 ± 0.00 | 95.31 ± 8.12 | — | — | — | 99.92 ± 0.06 | 0.648 ± 0.408 |
| Online | N5 | 81.25 ± 6.25 | 100.00 ± 0.00 | 83.33 ± 5.56 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/24) | 99.79 ± 0.33 | 0.639 ± 0.372 |
| Online | N6 | 45.42 ± 11.34 | 100.00 ± 0.00 | 48.75 ± 9.76 | 97.92 ± 3.61 | 2.08 ± 3.61 | 2.08% (1/48) | 99.92 ± 0.06 | 0.646 ± 0.425 |
| Online | N7 | 65.28 ± 14.22 | 100.00 ± 0.00 | 66.67 ± 13.54 | 97.92 ± 3.61 | 2.08 ± 3.61 | 2.08% (1/48) | 99.74 ± 0.21 | 0.714 ± 0.579 |
| Online | N8 | 68.15 ± 12.64 | 100.00 ± 0.00 | 69.64 ± 11.61 | 95.83 ± 7.22 | 4.17 ± 7.22 | 4.17% (2/48) | 99.91 ± 0.13 | 0.659 ± 0.429 |
| Rolling Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 1.893 ± 1.343 |
| Rolling Plain LwF | N2 | 83.33 ± 7.22 | 95.83 ± 7.22 | 89.58 ± 3.61 | — | — | — | 99.46 ± 0.49 | 1.895 ± 1.217 |
| Rolling Plain LwF | N3 | 86.46 ± 6.51 | 100.00 ± 0.00 | 90.97 ± 4.34 | — | — | — | 99.53 ± 0.38 | 1.827 ± 1.123 |
| Rolling Plain LwF | N4 | 86.81 ± 8.42 | 100.00 ± 0.00 | 90.10 ± 6.31 | — | — | — | 99.60 ± 0.22 | 1.825 ± 1.129 |
| Rolling Plain LwF | N5 | 82.81 ± 9.76 | 100.00 ± 0.00 | 84.72 ± 8.67 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/24) | 99.66 ± 0.08 | 1.623 ± 0.888 |
| Rolling Plain LwF | N6 | 57.92 ± 4.39 | 100.00 ± 0.00 | 59.58 ± 3.15 | 97.92 ± 3.61 | 2.08 ± 3.61 | 2.08% (1/48) | 99.65 ± 0.17 | 1.931 ± 1.310 |
| Rolling Plain LwF | N7 | 68.75 ± 10.26 | 100.00 ± 0.00 | 70.14 ± 9.45 | 97.92 ± 3.61 | 2.08 ± 3.61 | 2.08% (1/48) | 99.70 ± 0.14 | 1.840 ± 1.134 |
| Rolling Plain LwF | N8 | 71.73 ± 14.24 | 100.00 ± 0.00 | 72.92 ± 13.84 | 91.67 ± 7.22 | 8.33 ± 7.22 | 8.33% (4/48) | 99.77 ± 0.09 | 2.218 ± 1.653 |
| Origin-Anchored Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 2.292 ± 1.809 |
| Origin-Anchored Plain LwF | N2 | 66.67 ± 19.09 | 79.17 ± 26.02 | 72.92 ± 20.09 | — | — | — | 98.95 ± 0.38 | 2.499 ± 1.867 |
| Origin-Anchored Plain LwF | N3 | 77.08 ± 23.66 | 72.92 ± 13.01 | 75.69 ± 18.67 | — | — | — | 99.48 ± 0.28 | 2.361 ± 1.924 |
| Origin-Anchored Plain LwF | N4 | 69.44 ± 12.73 | 79.17 ± 19.09 | 71.88 ± 13.62 | — | — | — | 98.93 ± 0.94 | 2.464 ± 2.115 |
| Origin-Anchored Plain LwF | N5 | 73.44 ± 11.27 | 95.83 ± 7.22 | 75.46 ± 11.23 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/24) | 99.67 ± 0.08 | 2.322 ± 1.615 |
| Origin-Anchored Plain LwF | N6 | 67.08 ± 6.17 | 85.42 ± 15.73 | 66.67 ± 5.91 | 97.92 ± 3.61 | 2.08 ± 3.61 | 0.00% (0/47) | 99.78 ± 0.06 | 2.139 ± 1.493 |
| Origin-Anchored Plain LwF | N7 | 68.06 ± 7.39 | 87.50 ± 12.50 | 70.14 ± 7.32 | 91.67 ± 14.43 | 8.33 ± 14.43 | 6.38% (3/47) | 99.70 ± 0.06 | 2.038 ± 1.516 |
| Origin-Anchored Plain LwF | N8 | 69.64 ± 12.50 | 91.67 ± 7.22 | 71.13 ± 11.23 | 87.50 ± 21.65 | 12.50 ± 21.65 | 10.64% (5/47) | 99.75 ± 0.17 | 2.079 ± 1.563 |
| Dual-Anchor Plain LwF | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 99.43 ± 0.83 | 1.916 ± 1.388 |
| Dual-Anchor Plain LwF | N2 | 83.33 ± 19.09 | 91.67 ± 14.43 | 87.50 ± 6.25 | — | — | — | 99.14 ± 0.38 | 2.102 ± 1.372 |
| Dual-Anchor Plain LwF | N3 | 83.33 ± 7.86 | 95.83 ± 3.61 | 87.50 ± 4.17 | — | — | — | 99.50 ± 0.32 | 2.040 ± 1.302 |
| Dual-Anchor Plain LwF | N4 | 85.42 ± 5.51 | 100.00 ± 0.00 | 89.06 ± 4.13 | — | — | — | 99.50 ± 0.20 | 2.237 ± 1.622 |
| Dual-Anchor Plain LwF | N5 | 73.96 ± 7.86 | 100.00 ± 0.00 | 76.85 ± 6.99 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/24) | 99.63 ± 0.13 | 2.229 ± 1.527 |
| Dual-Anchor Plain LwF | N6 | 50.00 ± 4.33 | 95.83 ± 7.22 | 54.58 ± 2.60 | 97.92 ± 3.61 | 2.08 ± 3.61 | 2.08% (1/48) | 99.75 ± 0.10 | 2.112 ± 1.469 |
| Dual-Anchor Plain LwF | N7 | 64.24 ± 2.17 | 100.00 ± 0.00 | 68.75 ± 2.76 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/48) | 99.63 ± 0.20 | 2.355 ± 1.104 |
| Dual-Anchor Plain LwF | N8 | 66.37 ± 1.03 | 97.92 ± 3.61 | 69.94 ± 1.36 | 91.67 ± 9.55 | 8.33 ± 9.55 | 8.33% (4/48) | 99.67 ± 0.13 | 2.469 ± 1.355 |
| 10%-Buffer Hybrid LwF-Sleep | N1 | — | 62.50 ± 12.50 | 62.50 ± 12.50 | — | — | — | 99.04 ± 0.75 | 3.143 ± 1.807 |
| 10%-Buffer Hybrid LwF-Sleep | N2 | 72.92 ± 18.04 | 77.08 ± 13.01 | 75.00 ± 12.50 | — | — | — | 94.96 ± 5.23 | 3.080 ± 1.905 |
| 10%-Buffer Hybrid LwF-Sleep | N3 | 62.50 ± 16.54 | 81.25 ± 27.24 | 68.75 ± 18.75 | — | — | — | 98.60 ± 0.88 | 2.979 ± 1.652 |
| 10%-Buffer Hybrid LwF-Sleep | N4 | 63.19 ± 16.18 | 75.00 ± 21.65 | 66.15 ± 16.41 | — | — | — | 98.70 ± 0.72 | 3.541 ± 2.592 |
| 10%-Buffer Hybrid LwF-Sleep | N5 | 66.67 ± 6.51 | 70.83 ± 7.22 | 67.59 ± 6.99 | 66.67 ± 14.43 | 33.33 ± 14.43 | 0.00% (0/16) | 97.60 ± 2.81 | 3.630 ± 2.837 |
| 10%-Buffer Hybrid LwF-Sleep | N6 | 63.33 ± 16.31 | 79.17 ± 19.09 | 63.75 ± 16.91 | 70.83 ± 7.22 | 29.17 ± 7.22 | 11.11% (4/36) | 99.23 ± 0.54 | 3.645 ± 2.668 |
| 10%-Buffer Hybrid LwF-Sleep | N7 | 64.58 ± 15.34 | 85.42 ± 3.61 | 67.01 ± 11.43 | 62.50 ± 0.00 | 37.50 ± 0.00 | 19.44% (7/36) | 98.30 ± 1.80 | 3.775 ± 2.663 |
| 10%-Buffer Hybrid LwF-Sleep | N8 | 64.29 ± 11.81 | 83.33 ± 7.22 | 66.67 ± 10.35 | 62.50 ± 12.50 | 37.50 ± 12.50 | 22.22% (8/36) | 96.15 ± 5.66 | 3.400 ± 2.261 |
| Full CE Replay | N1 | — | 83.33 ± 19.09 | 83.33 ± 19.09 | — | — | — | 97.32 ± 4.62 | 1.947 ± 1.438 |
| Full CE Replay | N2 | 89.58 ± 9.55 | 87.50 ± 10.83 | 88.54 ± 1.80 | — | — | — | 99.76 ± 0.15 | 1.316 ± 0.951 |
| Full CE Replay | N3 | 86.46 ± 10.05 | 83.33 ± 7.22 | 85.42 ± 5.51 | — | — | — | 98.98 ± 1.53 | 1.351 ± 0.914 |
| Full CE Replay | N4 | 86.81 ± 1.20 | 79.17 ± 3.61 | 84.90 ± 0.90 | — | — | — | 99.90 ± 0.07 | 1.444 ± 0.739 |
| Full CE Replay | N5 | 78.13 ± 1.56 | 45.83 ± 7.22 | 76.85 ± 2.12 | 25.00 ± 0.00 | 75.00 ± 0.00 | 0.00% (0/6) | 99.95 ± 0.04 | 1.465 ± 0.825 |
| Full CE Replay | N6 | 69.17 ± 5.20 | 45.83 ± 7.22 | 67.92 ± 1.91 | 33.33 ± 19.09 | 66.67 ± 19.09 | 25.00% (4/16) | 99.68 ± 0.40 | 1.235 ± 0.703 |
| Full CE Replay | N7 | 70.49 ± 7.54 | 60.42 ± 3.61 | 70.14 ± 4.34 | 39.58 ± 18.04 | 60.42 ± 18.04 | 31.25% (5/16) | 99.89 ± 0.07 | 1.362 ± 0.720 |
| Full CE Replay | N8 | 68.45 ± 4.92 | 50.00 ± 16.54 | 66.37 ± 4.92 | 31.25 ± 6.25 | 68.75 ± 6.25 | 43.75% (7/16) | 99.88 ± 0.05 | 1.298 ± 0.765 |
| Full Sleep Uniform KL | N1 | — | 79.17 ± 14.43 | 79.17 ± 14.43 | — | — | — | 99.72 ± 0.21 | 2.461 ± 1.506 |
| Full Sleep Uniform KL | N2 | 87.50 ± 12.50 | 83.33 ± 7.22 | 85.42 ± 9.55 | — | — | — | 98.40 ± 2.21 | 1.894 ± 0.896 |
| Full Sleep Uniform KL | N3 | 89.58 ± 3.61 | 79.17 ± 7.22 | 86.11 ± 2.41 | — | — | — | 98.18 ± 2.12 | 1.912 ± 0.972 |
| Full Sleep Uniform KL | N4 | 88.19 ± 1.20 | 79.17 ± 7.22 | 85.94 ± 1.56 | — | — | — | 98.17 ± 2.74 | 1.983 ± 0.869 |
| Full Sleep Uniform KL | N5 | 80.21 ± 1.80 | 45.83 ± 14.43 | 77.78 ± 2.78 | 33.33 ± 14.43 | 66.67 ± 14.43 | 0.00% (0/8) | 97.76 ± 3.15 | 1.977 ± 0.972 |
| Full Sleep Uniform KL | N6 | 67.08 ± 4.02 | 47.92 ± 18.04 | 68.33 ± 5.64 | 25.00 ± 12.50 | 75.00 ± 12.50 | 14.29% (2/14) | 98.34 ± 1.84 | 2.022 ± 1.065 |
| Full Sleep Uniform KL | N7 | 68.75 ± 4.17 | 64.58 ± 3.61 | 69.44 ± 3.94 | 33.33 ± 7.22 | 66.67 ± 7.22 | 14.29% (2/14) | 99.21 ± 0.87 | 2.272 ± 1.473 |
| Full Sleep Uniform KL | N8 | 70.83 ± 3.61 | 60.42 ± 15.73 | 70.83 ± 4.49 | 37.50 ± 0.00 | 62.50 ± 0.00 | 42.86% (6/14) | 99.08 ± 0.71 | 2.014 ± 1.111 |
| FormatControl | N1 | — | 47.92 ± 3.61 | 47.92 ± 3.61 | — | — | — | 99.98 ± 0.03 | 2.981 ± 1.453 |
| FormatControl | N2 | 47.92 ± 3.61 | 50.00 ± 18.75 | 48.96 ± 10.97 | — | — | — | 99.98 ± 0.02 | 2.260 ± 1.403 |
| FormatControl | N3 | 47.92 ± 10.97 | 43.75 ± 18.75 | 46.53 ± 6.36 | — | — | — | 99.98 ± 0.03 | 2.456 ± 1.509 |
| FormatControl | N4 | 46.53 ± 6.36 | 54.17 ± 7.22 | 48.44 ± 3.13 | — | — | — | 99.95 ± 0.07 | 2.202 ± 1.330 |
| FormatControl | N5 | 52.60 ± 1.80 | 52.08 ± 9.55 | 50.93 ± 0.80 | 66.67 ± 14.43 | 33.33 ± 14.43 | 0.00% (0/16) | 99.95 ± 0.07 | 2.288 ± 1.207 |
| FormatControl | N6 | 52.08 ± 6.29 | 54.17 ± 9.55 | 52.92 ± 4.39 | 64.58 ± 14.43 | 35.42 ± 14.43 | 0.00% (0/31) | 99.95 ± 0.07 | 2.339 ± 1.677 |
| FormatControl | N7 | 51.39 ± 4.21 | 56.25 ± 10.83 | 53.82 ± 4.21 | 64.58 ± 14.43 | 35.42 ± 14.43 | 0.00% (0/31) | 99.95 ± 0.08 | 2.154 ± 1.356 |
| FormatControl | N8 | 51.79 ± 3.89 | 50.00 ± 6.25 | 52.98 ± 3.38 | 64.58 ± 14.43 | 35.42 ± 14.43 | 0.00% (0/31) | 99.95 ± 0.08 | 2.408 ± 1.731 |

</details>

<details>
<summary>Held-out · Disjoint</summary>

| Arm | Night | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | N1 | — | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — | — | 99.97 ± 0.03 | 0.721 ± 0.334 |
| Online | N2 | 97.50 ± 5.59 | 100.00 ± 0.00 | 98.75 ± 2.80 | — | — | — | 99.91 ± 0.07 | 0.711 ± 0.344 |
| Online | N3 | 96.25 ± 5.59 | 100.00 ± 0.00 | 97.50 ± 3.73 | — | — | — | 99.85 ± 0.20 | 0.658 ± 0.313 |
| Online | N4 | 98.33 ± 2.28 | 100.00 ± 0.00 | 98.75 ± 1.71 | — | — | — | 99.89 ± 0.07 | 0.784 ± 0.533 |
| Online | N5 | 98.13 ± 2.80 | 100.00 ± 0.00 | 98.50 ± 2.24 | — | — | — | 99.92 ± 0.13 | 0.722 ± 0.364 |
| Online | N6 | 98.75 ± 1.77 | 100.00 ± 0.00 | 98.96 ± 1.47 | — | — | — | 99.95 ± 0.05 | 0.784 ± 0.354 |
| Online | N7 | 92.08 ± 16.56 | 100.00 ± 0.00 | 93.21 ± 14.20 | — | — | — | 99.91 ± 0.12 | 0.676 ± 0.340 |
| Online | N8 | 97.32 ± 5.05 | 100.00 ± 0.00 | 97.66 ± 4.42 | — | — | — | 99.92 ± 0.08 | 0.724 ± 0.378 |
| Rolling Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 2.105 ± 1.131 |
| Rolling Plain LwF | N2 | 88.75 ± 12.81 | 90.00 ± 10.46 | 89.38 ± 9.27 | — | — | — | 99.38 ± 0.74 | 2.063 ± 1.221 |
| Rolling Plain LwF | N3 | 81.25 ± 15.47 | 92.50 ± 16.77 | 85.00 ± 13.29 | — | — | — | 99.67 ± 0.36 | 1.950 ± 1.098 |
| Rolling Plain LwF | N4 | 88.75 ± 7.45 | 98.75 ± 2.80 | 91.25 ± 6.11 | — | — | — | 99.71 ± 0.27 | 1.916 ± 1.013 |
| Rolling Plain LwF | N5 | 86.25 ± 13.04 | 97.50 ± 5.59 | 88.50 ± 11.37 | — | — | — | 99.75 ± 0.23 | 1.900 ± 1.106 |
| Rolling Plain LwF | N6 | 89.25 ± 8.18 | 100.00 ± 0.00 | 91.04 ± 6.81 | — | — | — | 99.83 ± 0.18 | 1.952 ± 1.171 |
| Rolling Plain LwF | N7 | 87.29 ± 12.51 | 100.00 ± 0.00 | 89.11 ± 10.72 | — | — | — | 99.84 ± 0.15 | 1.906 ± 1.261 |
| Rolling Plain LwF | N8 | 90.36 ± 10.13 | 100.00 ± 0.00 | 91.56 ± 8.86 | — | — | — | 99.83 ± 0.18 | 1.986 ± 1.072 |
| Origin-Anchored Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 1.859 ± 0.921 |
| Origin-Anchored Plain LwF | N2 | 81.25 ± 17.68 | 92.50 ± 8.15 | 86.88 ± 12.38 | — | — | — | 99.27 ± 1.10 | 1.842 ± 0.831 |
| Origin-Anchored Plain LwF | N3 | 86.25 ± 19.09 | 88.75 ± 18.96 | 87.08 ± 18.66 | — | — | — | 99.29 ± 1.01 | 1.787 ± 0.718 |
| Origin-Anchored Plain LwF | N4 | 83.75 ± 11.06 | 86.25 ± 15.56 | 84.38 ± 10.19 | — | — | — | 99.53 ± 0.46 | 1.883 ± 0.799 |
| Origin-Anchored Plain LwF | N5 | 80.94 ± 17.34 | 88.75 ± 15.56 | 82.50 ± 16.79 | — | — | — | 99.83 ± 0.16 | 1.991 ± 0.874 |
| Origin-Anchored Plain LwF | N6 | 78.00 ± 11.94 | 83.75 ± 15.05 | 78.96 ± 10.61 | — | — | — | 99.33 ± 1.12 | 1.769 ± 0.750 |
| Origin-Anchored Plain LwF | N7 | 80.00 ± 10.14 | 87.50 ± 15.31 | 81.07 ± 10.01 | — | — | — | 99.79 ± 0.22 | 1.760 ± 0.803 |
| Origin-Anchored Plain LwF | N8 | 74.64 ± 21.22 | 82.50 ± 24.37 | 75.63 ± 21.47 | — | — | — | 99.66 ± 0.36 | 1.752 ± 0.861 |
| Dual-Anchor Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 1.793 ± 0.707 |
| Dual-Anchor Plain LwF | N2 | 88.75 ± 6.85 | 90.00 ± 9.48 | 89.38 ± 7.19 | — | — | — | 99.31 ± 0.88 | 2.278 ± 1.007 |
| Dual-Anchor Plain LwF | N3 | 83.75 ± 17.46 | 85.00 ± 20.54 | 84.17 ± 17.28 | — | — | — | 99.18 ± 1.04 | 2.182 ± 0.935 |
| Dual-Anchor Plain LwF | N4 | 80.83 ± 6.97 | 97.50 ± 5.59 | 85.00 ± 6.01 | — | — | — | 99.46 ± 0.49 | 2.172 ± 1.021 |
| Dual-Anchor Plain LwF | N5 | 85.63 ± 9.20 | 100.00 ± 0.00 | 88.50 ± 7.36 | — | — | — | 99.68 ± 0.32 | 2.324 ± 1.256 |
| Dual-Anchor Plain LwF | N6 | 81.25 ± 11.99 | 96.25 ± 8.39 | 83.75 ± 10.48 | — | — | — | 99.49 ± 0.62 | 2.096 ± 0.942 |
| Dual-Anchor Plain LwF | N7 | 84.38 ± 9.69 | 97.50 ± 5.59 | 86.25 ± 7.90 | — | — | — | 99.47 ± 0.46 | 2.242 ± 1.194 |
| Dual-Anchor Plain LwF | N8 | 85.71 ± 9.57 | 100.00 ± 0.00 | 87.50 ± 8.38 | — | — | — | 99.68 ± 0.21 | 2.413 ± 1.016 |
| 10%-Buffer Hybrid LwF-Sleep | N1 | — | 67.50 ± 27.39 | 67.50 ± 27.39 | — | — | — | 98.80 ± 1.42 | 3.001 ± 1.590 |
| 10%-Buffer Hybrid LwF-Sleep | N2 | 73.75 ± 11.18 | 67.50 ± 18.96 | 70.63 ± 14.25 | — | — | — | 99.14 ± 0.97 | 2.888 ± 1.593 |
| 10%-Buffer Hybrid LwF-Sleep | N3 | 65.63 ± 11.90 | 77.50 ± 10.46 | 69.58 ± 6.69 | — | — | — | 99.69 ± 0.46 | 2.783 ± 1.384 |
| 10%-Buffer Hybrid LwF-Sleep | N4 | 69.17 ± 11.64 | 82.50 ± 18.96 | 72.50 ± 10.69 | — | — | — | 99.56 ± 0.53 | 2.876 ± 1.224 |
| 10%-Buffer Hybrid LwF-Sleep | N5 | 66.25 ± 7.46 | 82.50 ± 14.25 | 69.50 ± 7.58 | — | — | — | 99.38 ± 0.70 | 2.808 ± 1.271 |
| 10%-Buffer Hybrid LwF-Sleep | N6 | 68.25 ± 6.94 | 87.50 ± 12.50 | 71.46 ± 6.23 | — | — | — | 98.50 ± 1.79 | 2.745 ± 1.285 |
| 10%-Buffer Hybrid LwF-Sleep | N7 | 68.54 ± 5.48 | 81.25 ± 15.31 | 70.36 ± 3.18 | — | — | — | 99.02 ± 1.22 | 2.740 ± 1.232 |
| 10%-Buffer Hybrid LwF-Sleep | N8 | 67.50 ± 8.05 | 87.50 ± 8.84 | 70.00 ± 6.60 | — | — | — | 98.56 ± 1.46 | 2.864 ± 1.014 |
| Full CE Replay | N1 | — | 98.75 ± 2.80 | 98.75 ± 2.80 | — | — | — | 99.93 ± 0.07 | 1.666 ± 0.557 |
| Full CE Replay | N2 | 97.50 ± 5.59 | 86.25 ± 14.25 | 91.88 ± 9.78 | — | — | — | 99.93 ± 0.07 | 1.216 ± 0.370 |
| Full CE Replay | N3 | 94.38 ± 6.40 | 85.00 ± 16.89 | 91.25 ± 7.28 | — | — | — | 99.94 ± 0.07 | 1.156 ± 0.500 |
| Full CE Replay | N4 | 90.83 ± 5.23 | 71.25 ± 16.30 | 85.94 ± 5.18 | — | — | — | 99.58 ± 0.69 | 1.104 ± 0.482 |
| Full CE Replay | N5 | 84.69 ± 4.87 | 75.00 ± 14.66 | 82.75 ± 5.55 | — | — | — | 99.92 ± 0.10 | 1.106 ± 0.539 |
| Full CE Replay | N6 | 86.50 ± 5.26 | 63.75 ± 6.85 | 82.71 ± 4.75 | — | — | — | 99.94 ± 0.07 | 1.125 ± 0.560 |
| Full CE Replay | N7 | 81.88 ± 4.92 | 55.00 ± 14.25 | 78.04 ± 5.60 | — | — | — | 99.94 ± 0.05 | 1.086 ± 0.524 |
| Full CE Replay | N8 | 80.00 ± 5.00 | 63.75 ± 28.09 | 77.97 ± 6.75 | — | — | — | 99.94 ± 0.04 | 1.136 ± 0.514 |
| Full Sleep Uniform KL | N1 | — | 82.50 ± 14.25 | 82.50 ± 14.25 | — | — | — | 99.81 ± 0.35 | 2.248 ± 1.116 |
| Full Sleep Uniform KL | N2 | 81.25 ± 12.50 | 73.75 ± 16.18 | 77.50 ± 7.78 | — | — | — | 99.43 ± 0.47 | 1.736 ± 0.813 |
| Full Sleep Uniform KL | N3 | 85.00 ± 10.46 | 80.00 ± 8.15 | 83.33 ± 7.06 | — | — | — | 99.54 ± 0.60 | 1.712 ± 0.881 |
| Full Sleep Uniform KL | N4 | 81.25 ± 7.80 | 71.25 ± 10.46 | 78.75 ± 3.60 | — | — | — | 99.67 ± 0.51 | 1.734 ± 0.863 |
| Full Sleep Uniform KL | N5 | 79.06 ± 4.07 | 76.25 ± 16.77 | 78.50 ± 6.34 | — | — | — | 98.43 ± 2.47 | 1.763 ± 0.933 |
| Full Sleep Uniform KL | N6 | 82.50 ± 4.05 | 66.25 ± 19.57 | 79.79 ± 5.54 | — | — | — | 99.71 ± 0.31 | 1.832 ± 1.162 |
| Full Sleep Uniform KL | N7 | 78.54 ± 4.39 | 58.75 ± 13.69 | 75.71 ± 2.99 | — | — | — | 99.76 ± 0.24 | 1.766 ± 0.813 |
| Full Sleep Uniform KL | N8 | 76.79 ± 5.21 | 58.75 ± 21.47 | 74.53 ± 6.98 | — | — | — | 99.73 ± 0.27 | 1.818 ± 0.925 |
| FormatControl | N1 | — | 52.50 ± 13.69 | 52.50 ± 13.69 | — | — | — | 99.89 ± 0.20 | 2.512 ± 1.414 |
| FormatControl | N2 | 52.50 ± 13.69 | 45.00 ± 10.27 | 48.75 ± 6.48 | — | — | — | 99.88 ± 0.24 | 1.828 ± 0.892 |
| FormatControl | N3 | 49.38 ± 7.46 | 50.00 ± 7.65 | 49.58 ± 5.78 | — | — | — | 99.89 ± 0.21 | 1.698 ± 0.790 |
| FormatControl | N4 | 49.58 ± 5.78 | 48.75 ± 10.27 | 49.38 ± 5.91 | — | — | — | 99.88 ± 0.23 | 1.806 ± 0.805 |
| FormatControl | N5 | 49.69 ± 6.29 | 62.50 ± 14.66 | 52.25 ± 5.55 | — | — | — | 99.89 ± 0.22 | 2.002 ± 1.163 |
| FormatControl | N6 | 52.00 ± 5.49 | 47.50 ± 13.69 | 51.25 ± 6.65 | — | — | — | 99.86 ± 0.20 | 2.014 ± 1.294 |
| FormatControl | N7 | 51.04 ± 6.63 | 40.00 ± 12.96 | 49.46 ± 4.67 | — | — | — | 99.87 ± 0.18 | 1.902 ± 1.131 |
| FormatControl | N8 | 49.29 ± 4.48 | 52.50 ± 9.48 | 49.69 ± 4.26 | — | — | — | 99.87 ± 0.18 | 2.034 ± 1.226 |

</details>

<details>
<summary>Held-out · Revisions</summary>

| Arm | Night | Prior % | Current % | Latest % | Revised latest % | Obsolete % | Conditional reversal | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | N1 | — | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — | — | 99.97 ± 0.03 | 0.689 ± 0.446 |
| Online | N2 | 97.50 ± 5.59 | 100.00 ± 0.00 | 98.75 ± 2.80 | — | — | — | 99.91 ± 0.07 | 0.638 ± 0.439 |
| Online | N3 | 96.25 ± 5.59 | 100.00 ± 0.00 | 97.50 ± 3.73 | — | — | — | 99.85 ± 0.20 | 0.651 ± 0.351 |
| Online | N4 | 98.33 ± 2.28 | 100.00 ± 0.00 | 98.75 ± 1.71 | — | — | — | 99.89 ± 0.07 | 0.592 ± 0.284 |
| Online | N5 | 70.63 ± 28.67 | 100.00 ± 0.00 | 73.89 ± 25.49 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/40) | 99.77 ± 0.42 | 0.659 ± 0.376 |
| Online | N6 | 66.25 ± 14.66 | 100.00 ± 0.00 | 66.50 ± 15.09 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/80) | 99.84 ± 0.19 | 0.635 ± 0.357 |
| Online | N7 | 69.17 ± 11.16 | 100.00 ± 0.00 | 70.00 ± 10.89 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.00% (0/80) | 99.81 ± 0.18 | 0.852 ± 0.575 |
| Online | N8 | 77.14 ± 10.39 | 100.00 ± 0.00 | 77.86 ± 10.01 | 96.25 ± 8.39 | 3.75 ± 8.39 | 3.75% (3/80) | 99.93 ± 0.06 | 0.608 ± 0.332 |
| Rolling Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 1.783 ± 1.266 |
| Rolling Plain LwF | N2 | 88.75 ± 12.81 | 90.00 ± 10.46 | 89.38 ± 9.27 | — | — | — | 99.38 ± 0.74 | 1.854 ± 1.308 |
| Rolling Plain LwF | N3 | 81.25 ± 15.47 | 92.50 ± 16.77 | 85.00 ± 13.29 | — | — | — | 99.67 ± 0.36 | 1.790 ± 1.219 |
| Rolling Plain LwF | N4 | 88.75 ± 7.45 | 98.75 ± 2.80 | 91.25 ± 6.11 | — | — | — | 99.71 ± 0.27 | 1.860 ± 1.434 |
| Rolling Plain LwF | N5 | 61.56 ± 19.57 | 97.50 ± 5.59 | 65.83 ± 17.39 | 95.00 ± 11.18 | 5.00 ± 11.18 | 0.00% (0/38) | 99.77 ± 0.23 | 1.775 ± 1.265 |
| Rolling Plain LwF | N6 | 53.00 ± 11.37 | 100.00 ± 0.00 | 55.25 ± 10.17 | 96.25 ± 5.59 | 3.75 ± 5.59 | 3.85% (3/78) | 99.83 ± 0.16 | 1.894 ± 1.548 |
| Rolling Plain LwF | N7 | 61.67 ± 11.37 | 100.00 ± 0.00 | 62.92 ± 10.96 | 97.50 ± 3.42 | 2.50 ± 3.42 | 2.56% (2/78) | 99.77 ± 0.24 | 1.716 ± 1.243 |
| Rolling Plain LwF | N8 | 63.21 ± 7.10 | 98.75 ± 2.80 | 65.71 ± 5.98 | 90.00 ± 16.30 | 10.00 ± 16.30 | 10.26% (8/78) | 99.78 ± 0.22 | 1.832 ± 1.492 |
| Origin-Anchored Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 1.675 ± 1.234 |
| Origin-Anchored Plain LwF | N2 | 81.25 ± 17.68 | 92.50 ± 8.15 | 86.88 ± 12.38 | — | — | — | 99.27 ± 1.10 | 1.678 ± 0.993 |
| Origin-Anchored Plain LwF | N3 | 86.25 ± 19.09 | 88.75 ± 18.96 | 87.08 ± 18.66 | — | — | — | 99.29 ± 1.01 | 1.572 ± 0.905 |
| Origin-Anchored Plain LwF | N4 | 83.75 ± 11.06 | 86.25 ± 15.56 | 84.38 ± 10.19 | — | — | — | 99.53 ± 0.46 | 1.559 ± 0.842 |
| Origin-Anchored Plain LwF | N5 | 73.75 ± 16.81 | 90.00 ± 10.46 | 75.00 ± 16.40 | 95.00 ± 11.18 | 5.00 ± 11.18 | 0.00% (0/38) | 99.80 ± 0.19 | 1.655 ± 1.203 |
| Origin-Anchored Plain LwF | N6 | 59.75 ± 14.04 | 83.75 ± 23.22 | 61.00 ± 12.85 | 77.50 ± 25.62 | 22.50 ± 25.62 | 11.43% (8/70) | 99.50 ± 0.76 | 1.736 ± 1.248 |
| Origin-Anchored Plain LwF | N7 | 67.50 ± 15.33 | 92.50 ± 11.18 | 69.79 ± 12.39 | 92.50 ± 6.85 | 7.50 ± 6.85 | 5.71% (4/70) | 99.81 ± 0.24 | 1.597 ± 0.900 |
| Origin-Anchored Plain LwF | N8 | 67.32 ± 13.42 | 85.00 ± 20.54 | 68.93 ± 12.73 | 68.75 ± 20.73 | 31.25 ± 20.73 | 21.43% (15/70) | 99.72 ± 0.38 | 1.596 ± 0.883 |
| Dual-Anchor Plain LwF | N1 | — | 86.25 ± 14.25 | 86.25 ± 14.25 | — | — | — | 99.81 ± 0.26 | 1.560 ± 0.871 |
| Dual-Anchor Plain LwF | N2 | 88.75 ± 6.85 | 90.00 ± 9.48 | 89.38 ± 7.19 | — | — | — | 99.31 ± 0.88 | 1.889 ± 0.931 |
| Dual-Anchor Plain LwF | N3 | 83.75 ± 17.46 | 85.00 ± 20.54 | 84.17 ± 17.28 | — | — | — | 99.18 ± 1.04 | 2.038 ± 1.268 |
| Dual-Anchor Plain LwF | N4 | 80.83 ± 6.97 | 97.50 ± 5.59 | 85.00 ± 6.01 | — | — | — | 99.46 ± 0.49 | 2.005 ± 1.197 |
| Dual-Anchor Plain LwF | N5 | 72.19 ± 19.34 | 95.00 ± 6.85 | 74.72 ± 17.96 | 95.00 ± 11.18 | 5.00 ± 11.18 | 0.00% (0/38) | 99.76 ± 0.21 | 2.364 ± 1.585 |
| Dual-Anchor Plain LwF | N6 | 64.50 ± 15.38 | 95.00 ± 6.85 | 64.50 ± 15.38 | 91.25 ± 10.46 | 8.75 ± 10.46 | 8.97% (7/78) | 99.61 ± 0.36 | 2.472 ± 1.714 |
| Dual-Anchor Plain LwF | N7 | 66.25 ± 16.89 | 100.00 ± 0.00 | 68.54 ± 14.74 | 95.00 ± 6.85 | 5.00 ± 6.85 | 5.13% (4/78) | 99.57 ± 0.31 | 2.419 ± 1.955 |
| Dual-Anchor Plain LwF | N8 | 70.89 ± 14.42 | 100.00 ± 0.00 | 73.75 ± 12.35 | 78.75 ± 16.30 | 21.25 ± 16.30 | 19.23% (15/78) | 99.70 ± 0.30 | 2.534 ± 1.946 |
| 10%-Buffer Hybrid LwF-Sleep | N1 | — | 67.50 ± 27.39 | 67.50 ± 27.39 | — | — | — | 98.80 ± 1.42 | 3.178 ± 2.135 |
| 10%-Buffer Hybrid LwF-Sleep | N2 | 73.75 ± 11.18 | 67.50 ± 18.96 | 70.63 ± 14.25 | — | — | — | 99.14 ± 0.97 | 2.827 ± 1.819 |
| 10%-Buffer Hybrid LwF-Sleep | N3 | 65.63 ± 11.90 | 77.50 ± 10.46 | 69.58 ± 6.69 | — | — | — | 99.69 ± 0.46 | 3.000 ± 2.173 |
| 10%-Buffer Hybrid LwF-Sleep | N4 | 69.17 ± 11.64 | 82.50 ± 18.96 | 72.50 ± 10.69 | — | — | — | 99.56 ± 0.53 | 2.651 ± 1.707 |
| 10%-Buffer Hybrid LwF-Sleep | N5 | 59.38 ± 10.13 | 82.50 ± 18.96 | 62.22 ± 9.13 | 80.00 ± 27.39 | 20.00 ± 27.39 | 0.00% (0/32) | 99.75 ± 0.36 | 2.467 ± 1.201 |
| 10%-Buffer Hybrid LwF-Sleep | N6 | 70.50 ± 11.51 | 78.75 ± 12.18 | 69.75 ± 10.62 | 71.25 ± 20.54 | 28.75 ± 20.54 | 12.90% (8/62) | 99.46 ± 0.61 | 2.751 ± 1.532 |
| 10%-Buffer Hybrid LwF-Sleep | N7 | 60.62 ± 5.82 | 67.50 ± 14.25 | 60.83 ± 6.69 | 60.00 ± 20.54 | 40.00 ± 20.54 | 22.58% (14/62) | 98.51 ± 1.76 | 2.485 ± 1.406 |
| 10%-Buffer Hybrid LwF-Sleep | N8 | 61.07 ± 9.73 | 82.50 ± 18.96 | 63.21 ± 9.16 | 63.75 ± 16.77 | 36.25 ± 16.77 | 32.26% (20/62) | 98.54 ± 1.26 | 2.474 ± 1.328 |
| Full CE Replay | N1 | — | 98.75 ± 2.80 | 98.75 ± 2.80 | — | — | — | 99.93 ± 0.07 | 1.479 ± 0.721 |
| Full CE Replay | N2 | 97.50 ± 5.59 | 86.25 ± 14.25 | 91.88 ± 9.78 | — | — | — | 99.93 ± 0.07 | 1.045 ± 0.579 |
| Full CE Replay | N3 | 94.38 ± 6.40 | 85.00 ± 16.89 | 91.25 ± 7.28 | — | — | — | 99.94 ± 0.07 | 1.097 ± 0.686 |
| Full CE Replay | N4 | 90.83 ± 5.23 | 71.25 ± 16.30 | 85.94 ± 5.18 | — | — | — | 99.58 ± 0.69 | 1.071 ± 0.625 |
| Full CE Replay | N5 | 71.25 ± 6.77 | 51.25 ± 20.92 | 71.67 ± 7.19 | 27.50 ± 28.50 | 72.50 ± 28.50 | 0.00% (0/11) | 99.48 ± 0.92 | 1.030 ± 0.611 |
| Full CE Replay | N6 | 70.50 ± 8.23 | 61.25 ± 14.25 | 71.25 ± 6.31 | 40.00 ± 28.50 | 60.00 ± 28.50 | 16.67% (5/30) | 99.91 ± 0.07 | 1.059 ± 0.650 |
| Full CE Replay | N7 | 73.75 ± 7.88 | 56.25 ± 12.50 | 70.42 ± 5.39 | 45.00 ± 16.77 | 55.00 ± 16.77 | 23.33% (7/30) | 99.70 ± 0.47 | 1.005 ± 0.581 |
| Full CE Replay | N8 | 69.64 ± 5.92 | 61.25 ± 17.90 | 67.50 ± 6.40 | 38.75 ± 20.92 | 61.25 ± 20.92 | 23.33% (7/30) | 99.95 ± 0.04 | 0.995 ± 0.574 |
| Full Sleep Uniform KL | N1 | — | 82.50 ± 14.25 | 82.50 ± 14.25 | — | — | — | 99.81 ± 0.35 | 2.338 ± 1.984 |
| Full Sleep Uniform KL | N2 | 81.25 ± 12.50 | 73.75 ± 16.18 | 77.50 ± 7.78 | — | — | — | 99.43 ± 0.47 | 1.774 ± 1.417 |
| Full Sleep Uniform KL | N3 | 85.00 ± 10.46 | 80.00 ± 8.15 | 83.33 ± 7.06 | — | — | — | 99.54 ± 0.60 | 1.837 ± 1.574 |
| Full Sleep Uniform KL | N4 | 81.25 ± 7.80 | 71.25 ± 10.46 | 78.75 ± 3.60 | — | — | — | 99.67 ± 0.51 | 1.708 ± 1.327 |
| Full Sleep Uniform KL | N5 | 67.19 ± 8.70 | 50.00 ± 23.39 | 68.06 ± 9.52 | 25.00 ± 25.00 | 75.00 ± 25.00 | 0.00% (0/10) | 99.70 ± 0.35 | 1.895 ± 1.612 |
| Full Sleep Uniform KL | N6 | 70.00 ± 5.66 | 61.25 ± 11.18 | 70.00 ± 4.92 | 40.00 ± 14.39 | 60.00 ± 14.39 | 10.34% (3/29) | 99.75 ± 0.27 | 1.641 ± 1.242 |
| Full Sleep Uniform KL | N7 | 72.50 ± 7.82 | 63.75 ± 13.55 | 71.67 ± 4.74 | 47.50 ± 5.59 | 52.50 ± 5.59 | 10.34% (3/29) | 99.78 ± 0.23 | 1.747 ± 1.243 |
| Full Sleep Uniform KL | N8 | 70.00 ± 5.45 | 65.00 ± 15.69 | 68.93 ± 5.03 | 38.75 ± 14.25 | 61.25 ± 14.25 | 17.24% (5/29) | 99.78 ± 0.21 | 1.816 ± 1.337 |
| FormatControl | N1 | — | 52.50 ± 13.69 | 52.50 ± 13.69 | — | — | — | 99.89 ± 0.20 | 2.162 ± 1.667 |
| FormatControl | N2 | 52.50 ± 13.69 | 45.00 ± 10.27 | 48.75 ± 6.48 | — | — | — | 99.88 ± 0.24 | 1.671 ± 1.130 |
| FormatControl | N3 | 49.38 ± 7.46 | 50.00 ± 7.65 | 49.58 ± 5.78 | — | — | — | 99.89 ± 0.21 | 1.596 ± 0.961 |
| FormatControl | N4 | 49.58 ± 5.78 | 48.75 ± 10.27 | 49.38 ± 5.91 | — | — | — | 99.88 ± 0.23 | 1.617 ± 0.866 |
| FormatControl | N5 | 46.56 ± 6.48 | 47.50 ± 8.39 | 47.78 ± 5.43 | 37.50 ± 15.31 | 62.50 ± 15.31 | 0.00% (0/15) | 99.89 ± 0.21 | 1.584 ± 1.020 |
| FormatControl | N6 | 50.50 ± 5.05 | 50.00 ± 9.88 | 48.75 ± 6.56 | 48.75 ± 5.23 | 51.25 ± 5.23 | 0.00% (0/39) | 99.87 ± 0.19 | 1.536 ± 0.878 |
| FormatControl | N7 | 48.54 ± 6.49 | 40.00 ± 12.96 | 47.08 ± 5.12 | 48.75 ± 5.23 | 51.25 ± 5.23 | 0.00% (0/39) | 99.88 ± 0.17 | 1.474 ± 0.804 |
| FormatControl | N8 | 47.50 ± 5.14 | 52.50 ± 9.48 | 48.04 ± 4.11 | 50.00 ± 6.25 | 50.00 ± 6.25 | 0.00% (0/39) | 99.88 ± 0.18 | 1.533 ± 0.842 |

</details>


## Verification

The matrix produced 1,024 nightly results with 64 slow updates each, or 65,536 measured slow updates. Both tracks matched exactly through N4 for every seed and arm across all recorded fields other than wall time.

```text
........................................................................ [ 47%]
........................................................................ [ 94%]
.........                                                                [100%]
153 passed in 863.55s (0:14:23)
```
