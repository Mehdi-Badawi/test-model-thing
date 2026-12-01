# Four-night recency-balanced benchmark

The matrix uses seeds 11, 22, and 33, a shared 160-update warmup per seed, a 64-slot buffer for replay arms, and 64 slow optimizer updates per arm per night. All eight baseline arms from `ecd470b` reproduced their per-seed probe metrics and reservoir counts.

Origin-KL 50/50 reached **70.83% S4 accuracy**, up **20.83 percentage points** from the uniform origin-KL arm with the same loss and up **25.00 points** from the stratified surprise-gated origin-KL arm. Against the matched uniform origin-KL arm, its S1–S3 mean fell 3.47 points and its all-4 mean rose 2.60 points. The original surprise-gated reservoir arm scored 68.75% on S4. Dual-anchor 50/50 reached 64.58% on S4 and retained more S1 accuracy than origin-KL 50/50 (56.25% and 45.83%, respectively).

The three 50/50 arms use the same uniformly stratified buffer and replay order. Night 1 spends all 64 updates on S1. On later nights, 32 updates go to the current session and 32 are divided evenly across earlier sessions. On Night 4 the extra prior updates go to S1 and S2. The latest bucket has 16 entries on Night 4 and is replayed twice. The dual arm captures the recent prior anchor before the first slow update. For this benchmark those logits come from the same slow weights as that session's frozen origin. Its recent prior KL objective differs by keeping the wake teacher on that session.

## Night 4 summary

Values are percentages, reported as mean ± sample standard deviation across seeds. Punctuation is the mean probability of `.` after the true value on all four sessions' held-out probes.

| Arm | S1 | S2 | S3 | S4 | S1–S3 mean | All-4 mean | Punctuation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 14.58 ± 13.01 | 47.92 ± 3.61 | 83.33 ± 7.22 | 95.83 ± 7.22 | 48.61 ± 2.41 | 60.42 ± 1.80 | 99.92 ± 0.09 |
| CE Replay (reservoir) | 62.50 ± 21.65 | 62.50 ± 25.00 | 62.50 ± 6.25 | 68.75 ± 6.25 | 62.50 ± 3.61 | 64.06 ± 3.12 | 99.99 ± 0.00 |
| CE Replay (session-stratified) | 54.17 ± 19.09 | 58.33 ± 14.43 | 68.75 ± 6.25 | 35.42 ± 13.01 | 60.42 ± 2.08 | 54.17 ± 2.39 | 99.97 ± 0.05 |
| Sleep Uniform KL (reservoir) | 54.17 ± 19.09 | 64.58 ± 18.04 | 62.50 ± 12.50 | 62.50 ± 21.65 | 60.42 ± 5.51 | 60.94 ± 1.56 | 98.41 ± 0.41 |
| Sleep Surprise-Gated KL (reservoir) | 45.83 ± 20.09 | 62.50 ± 12.50 | 66.67 ± 7.22 | 68.75 ± 10.83 | 58.33 ± 10.42 | 60.94 ± 5.63 | 99.13 ± 0.63 |
| Sleep Origin-Anchored Uniform KL (stratified) | 66.67 ± 14.43 | 60.42 ± 3.61 | 54.17 ± 7.22 | 50.00 ± 12.50 | 60.42 ± 2.08 | 57.81 ± 2.71 | 98.46 ± 1.19 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 68.75 ± 16.54 | 62.50 ± 12.50 | 56.25 ± 10.83 | 45.83 ± 7.22 | 62.50 ± 0.00 | 58.33 ± 1.80 | 99.60 ± 0.32 |
| `ce_replay_recency_50_50` | 45.83 ± 7.22 | 50.00 ± 12.50 | 75.00 ± 21.65 | 62.50 ± 0.00 | 56.94 ± 2.41 | 58.33 ± 1.80 | 95.98 ± 6.83 |
| `sleep_origin_kl_recency_50_50` | 45.83 ± 21.95 | 52.08 ± 15.73 | 72.92 ± 9.55 | 70.83 ± 14.43 | 56.94 ± 1.20 | 60.42 ± 3.25 | 96.87 ± 2.40 |
| `sleep_dual_anchor_kl_recency_50_50` | 56.25 ± 10.83 | 45.83 ± 14.43 | 72.92 ± 9.55 | 64.58 ± 9.55 | 58.33 ± 4.17 | 59.90 ± 0.90 | 96.27 ± 2.85 |
| FormatControl | 100.00 ± 0.00 | 16.67 ± 7.22 | 35.42 ± 13.01 | 33.33 ± 13.01 | 50.69 ± 3.18 | 46.35 ± 0.90 | 90.06 ± 14.77 |

## Held-out accuracy by night

Every night scores all four sessions on both held-out wrappers using only slow weights. Future sessions have yet to train and can overlap with earlier facts under different scopes.

| Arm | Probe | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- | --- |
| Online | S1 | 83.33 ± 19.09 | 41.67 ± 19.09 | 14.58 ± 9.55 | 14.58 ± 13.01 |
| Online | S2 | 27.08 ± 3.61 | 100.00 ± 0.00 | 70.83 ± 3.61 | 47.92 ± 3.61 |
| Online | S3 | 35.42 ± 3.61 | 39.58 ± 3.61 | 100.00 ± 0.00 | 83.33 ± 7.22 |
| Online | S4 | 45.83 ± 7.22 | 27.08 ± 13.01 | 37.50 ± 16.54 | 95.83 ± 7.22 |
| CE Replay (reservoir) | S1 | 100.00 ± 0.00 | 66.67 ± 14.43 | 60.42 ± 9.55 | 62.50 ± 21.65 |
| CE Replay (reservoir) | S2 | 20.83 ± 7.22 | 70.83 ± 15.73 | 70.83 ± 14.43 | 62.50 ± 25.00 |
| CE Replay (reservoir) | S3 | 39.58 ± 7.22 | 25.00 ± 6.25 | 62.50 ± 12.50 | 62.50 ± 6.25 |
| CE Replay (reservoir) | S4 | 33.33 ± 3.61 | 50.00 ± 6.25 | 29.17 ± 7.22 | 68.75 ± 6.25 |
| CE Replay (session-stratified) | S1 | 100.00 ± 0.00 | 72.92 ± 15.73 | 79.17 ± 26.02 | 54.17 ± 19.09 |
| CE Replay (session-stratified) | S2 | 20.83 ± 7.22 | 58.33 ± 13.01 | 58.33 ± 14.43 | 58.33 ± 14.43 |
| CE Replay (session-stratified) | S3 | 39.58 ± 7.22 | 25.00 ± 22.53 | 54.17 ± 7.22 | 68.75 ± 6.25 |
| CE Replay (session-stratified) | S4 | 33.33 ± 3.61 | 41.67 ± 3.61 | 29.17 ± 7.22 | 35.42 ± 13.01 |
| Sleep Uniform KL (reservoir) | S1 | 87.50 ± 12.50 | 70.83 ± 7.22 | 54.17 ± 7.22 | 54.17 ± 19.09 |
| Sleep Uniform KL (reservoir) | S2 | 20.83 ± 7.22 | 75.00 ± 12.50 | 75.00 ± 12.50 | 64.58 ± 18.04 |
| Sleep Uniform KL (reservoir) | S3 | 45.83 ± 7.22 | 14.58 ± 3.61 | 62.50 ± 12.50 | 62.50 ± 12.50 |
| Sleep Uniform KL (reservoir) | S4 | 39.58 ± 15.73 | 37.50 ± 0.00 | 33.33 ± 3.61 | 62.50 ± 21.65 |
| Sleep Surprise-Gated KL (reservoir) | S1 | 91.67 ± 14.43 | 72.92 ± 3.61 | 66.67 ± 7.22 | 45.83 ± 20.09 |
| Sleep Surprise-Gated KL (reservoir) | S2 | 20.83 ± 7.22 | 72.92 ± 3.61 | 77.08 ± 9.55 | 62.50 ± 12.50 |
| Sleep Surprise-Gated KL (reservoir) | S3 | 39.58 ± 9.55 | 29.17 ± 13.01 | 52.08 ± 9.55 | 66.67 ± 7.22 |
| Sleep Surprise-Gated KL (reservoir) | S4 | 43.75 ± 18.75 | 35.42 ± 13.01 | 37.50 ± 6.25 | 68.75 ± 10.83 |
| Sleep Origin-Anchored Uniform KL (stratified) | S1 | 87.50 ± 12.50 | 75.00 ± 12.50 | 68.75 ± 10.83 | 66.67 ± 14.43 |
| Sleep Origin-Anchored Uniform KL (stratified) | S2 | 20.83 ± 7.22 | 72.92 ± 13.01 | 64.58 ± 18.04 | 60.42 ± 3.61 |
| Sleep Origin-Anchored Uniform KL (stratified) | S3 | 45.83 ± 7.22 | 16.67 ± 3.61 | 52.08 ± 13.01 | 54.17 ± 7.22 |
| Sleep Origin-Anchored Uniform KL (stratified) | S4 | 39.58 ± 15.73 | 27.08 ± 3.61 | 31.25 ± 6.25 | 50.00 ± 12.50 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | S1 | 91.67 ± 14.43 | 77.08 ± 13.01 | 75.00 ± 33.07 | 68.75 ± 16.54 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | S2 | 20.83 ± 7.22 | 75.00 ± 12.50 | 58.33 ± 28.87 | 62.50 ± 12.50 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | S3 | 39.58 ± 9.55 | 22.92 ± 3.61 | 62.50 ± 12.50 | 56.25 ± 10.83 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | S4 | 43.75 ± 18.75 | 37.50 ± 6.25 | 29.17 ± 9.55 | 45.83 ± 7.22 |
| `ce_replay_recency_50_50` | S1 | 100.00 ± 0.00 | 79.17 ± 14.43 | 60.42 ± 15.73 | 45.83 ± 7.22 |
| `ce_replay_recency_50_50` | S2 | 20.83 ± 7.22 | 60.42 ± 3.61 | 72.92 ± 3.61 | 50.00 ± 12.50 |
| `ce_replay_recency_50_50` | S3 | 39.58 ± 7.22 | 25.00 ± 12.50 | 70.83 ± 19.09 | 75.00 ± 21.65 |
| `ce_replay_recency_50_50` | S4 | 33.33 ± 3.61 | 37.50 ± 0.00 | 31.25 ± 6.25 | 62.50 ± 0.00 |
| `sleep_origin_kl_recency_50_50` | S1 | 87.50 ± 12.50 | 81.25 ± 10.83 | 64.58 ± 13.01 | 45.83 ± 21.95 |
| `sleep_origin_kl_recency_50_50` | S2 | 20.83 ± 7.22 | 68.75 ± 10.83 | 58.33 ± 7.22 | 52.08 ± 15.73 |
| `sleep_origin_kl_recency_50_50` | S3 | 45.83 ± 7.22 | 18.75 ± 6.25 | 68.75 ± 6.25 | 72.92 ± 9.55 |
| `sleep_origin_kl_recency_50_50` | S4 | 39.58 ± 15.73 | 29.17 ± 9.55 | 29.17 ± 19.09 | 70.83 ± 14.43 |
| `sleep_dual_anchor_kl_recency_50_50` | S1 | 87.50 ± 12.50 | 83.33 ± 14.43 | 60.42 ± 13.01 | 56.25 ± 10.83 |
| `sleep_dual_anchor_kl_recency_50_50` | S2 | 20.83 ± 7.22 | 66.67 ± 14.43 | 68.75 ± 22.53 | 45.83 ± 14.43 |
| `sleep_dual_anchor_kl_recency_50_50` | S3 | 45.83 ± 7.22 | 16.67 ± 3.61 | 70.83 ± 14.43 | 72.92 ± 9.55 |
| `sleep_dual_anchor_kl_recency_50_50` | S4 | 39.58 ± 15.73 | 27.08 ± 3.61 | 29.17 ± 19.09 | 64.58 ± 9.55 |
| FormatControl | S1 | 87.50 ± 12.50 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| FormatControl | S2 | 20.83 ± 7.22 | 20.83 ± 7.22 | 25.00 ± 12.50 | 16.67 ± 7.22 |
| FormatControl | S3 | 45.83 ± 7.22 | 37.50 ± 6.25 | 35.42 ± 3.61 | 35.42 ± 13.01 |
| FormatControl | S4 | 39.58 ± 15.73 | 31.25 ± 16.54 | 25.00 ± 21.65 | 33.33 ± 13.01 |

## Held-out punctuation by night

| Arm | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- |
| Online | 99.99 ± 0.01 | 99.98 ± 0.03 | 99.95 ± 0.08 | 99.92 ± 0.09 |
| CE Replay (reservoir) | 99.20 ± 1.37 | 99.94 ± 0.11 | 99.97 ± 0.04 | 99.99 ± 0.00 |
| CE Replay (session-stratified) | 99.20 ± 1.37 | 99.98 ± 0.04 | 100.00 ± 0.00 | 99.97 ± 0.05 |
| Sleep Uniform KL (reservoir) | 92.17 ± 7.41 | 98.18 ± 1.67 | 98.06 ± 1.33 | 98.41 ± 0.41 |
| Sleep Surprise-Gated KL (reservoir) | 99.12 ± 0.88 | 98.60 ± 1.03 | 97.41 ± 2.31 | 99.13 ± 0.63 |
| Sleep Origin-Anchored Uniform KL (stratified) | 92.17 ± 7.41 | 97.00 ± 2.60 | 96.95 ± 3.15 | 98.46 ± 1.19 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 99.12 ± 0.88 | 99.41 ± 0.57 | 99.32 ± 0.70 | 99.60 ± 0.32 |
| `ce_replay_recency_50_50` | 99.20 ± 1.37 | 99.99 ± 0.01 | 99.77 ± 0.38 | 95.98 ± 6.83 |
| `sleep_origin_kl_recency_50_50` | 92.17 ± 7.41 | 97.98 ± 1.79 | 98.04 ± 1.62 | 96.87 ± 2.40 |
| `sleep_dual_anchor_kl_recency_50_50` | 92.17 ± 7.41 | 97.86 ± 1.77 | 98.11 ± 1.05 | 96.27 ± 2.85 |
| FormatControl | 92.17 ± 7.41 | 93.25 ± 8.57 | 95.11 ± 7.27 | 90.06 ± 14.77 |

## Night 4 by seed

| Arm | Seed | S1 | S2 | S3 | S4 | S1–S3 mean | All-4 mean | Punctuation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 11 | 0.00 | 50.00 | 87.50 | 100.00 | 45.83 | 59.38 | 99.82 |
| Online | 22 | 18.75 | 43.75 | 87.50 | 87.50 | 50.00 | 59.38 | 99.95 |
| Online | 33 | 25.00 | 50.00 | 75.00 | 100.00 | 50.00 | 62.50 | 100.00 |
| CE Replay (reservoir) | 11 | 87.50 | 37.50 | 56.25 | 62.50 | 60.42 | 60.94 | 99.99 |
| CE Replay (reservoir) | 22 | 50.00 | 87.50 | 62.50 | 68.75 | 66.67 | 67.19 | 100.00 |
| CE Replay (reservoir) | 33 | 50.00 | 62.50 | 68.75 | 75.00 | 60.42 | 64.06 | 100.00 |
| CE Replay (session-stratified) | 11 | 50.00 | 50.00 | 75.00 | 50.00 | 58.33 | 56.25 | 99.92 |
| CE Replay (session-stratified) | 22 | 75.00 | 50.00 | 62.50 | 31.25 | 62.50 | 54.69 | 100.00 |
| CE Replay (session-stratified) | 33 | 37.50 | 75.00 | 68.75 | 25.00 | 60.42 | 51.56 | 99.99 |
| Sleep Uniform KL (reservoir) | 11 | 75.00 | 43.75 | 50.00 | 75.00 | 56.25 | 60.94 | 97.96 |
| Sleep Uniform KL (reservoir) | 22 | 50.00 | 75.00 | 75.00 | 37.50 | 66.67 | 59.38 | 98.77 |
| Sleep Uniform KL (reservoir) | 33 | 37.50 | 75.00 | 62.50 | 75.00 | 58.33 | 62.50 | 98.49 |
| Sleep Surprise-Gated KL (reservoir) | 11 | 31.25 | 50.00 | 62.50 | 75.00 | 47.92 | 54.69 | 99.74 |
| Sleep Surprise-Gated KL (reservoir) | 22 | 68.75 | 62.50 | 75.00 | 56.25 | 68.75 | 65.62 | 98.49 |
| Sleep Surprise-Gated KL (reservoir) | 33 | 37.50 | 75.00 | 62.50 | 75.00 | 58.33 | 62.50 | 99.16 |
| Sleep Origin-Anchored Uniform KL (stratified) | 11 | 75.00 | 56.25 | 50.00 | 37.50 | 60.42 | 54.69 | 99.48 |
| Sleep Origin-Anchored Uniform KL (stratified) | 22 | 75.00 | 62.50 | 50.00 | 50.00 | 62.50 | 59.38 | 98.75 |
| Sleep Origin-Anchored Uniform KL (stratified) | 33 | 50.00 | 62.50 | 62.50 | 62.50 | 58.33 | 59.38 | 97.15 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 11 | 75.00 | 50.00 | 62.50 | 50.00 | 62.50 | 59.38 | 99.97 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 22 | 81.25 | 62.50 | 43.75 | 37.50 | 62.50 | 56.25 | 99.48 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 33 | 50.00 | 75.00 | 62.50 | 50.00 | 62.50 | 59.38 | 99.35 |
| `ce_replay_recency_50_50` | 11 | 37.50 | 37.50 | 100.00 | 62.50 | 58.33 | 59.38 | 99.99 |
| `ce_replay_recency_50_50` | 22 | 50.00 | 62.50 | 62.50 | 62.50 | 58.33 | 59.38 | 88.09 |
| `ce_replay_recency_50_50` | 33 | 50.00 | 50.00 | 62.50 | 62.50 | 54.17 | 56.25 | 99.85 |
| `sleep_origin_kl_recency_50_50` | 11 | 25.00 | 68.75 | 81.25 | 62.50 | 58.33 | 59.38 | 99.62 |
| `sleep_origin_kl_recency_50_50` | 22 | 68.75 | 37.50 | 62.50 | 62.50 | 56.25 | 57.81 | 95.81 |
| `sleep_origin_kl_recency_50_50` | 33 | 43.75 | 50.00 | 75.00 | 87.50 | 56.25 | 64.06 | 95.20 |
| `sleep_dual_anchor_kl_recency_50_50` | 11 | 43.75 | 62.50 | 81.25 | 56.25 | 62.50 | 60.94 | 99.16 |
| `sleep_dual_anchor_kl_recency_50_50` | 22 | 62.50 | 37.50 | 75.00 | 62.50 | 58.33 | 59.38 | 96.20 |
| `sleep_dual_anchor_kl_recency_50_50` | 33 | 62.50 | 37.50 | 62.50 | 75.00 | 54.17 | 59.38 | 93.46 |
| FormatControl | 11 | 100.00 | 12.50 | 31.25 | 43.75 | 47.92 | 46.88 | 99.87 |
| FormatControl | 22 | 100.00 | 25.00 | 25.00 | 37.50 | 50.00 | 46.88 | 97.25 |
| FormatControl | 33 | 100.00 | 12.50 | 50.00 | 18.75 | 54.17 | 45.31 | 73.08 |

## Exact slow optimizer updates

Each cell lists S1, S2, S3, and S4 updates in that order, with the 160 warmup updates excluded. Every row totals 64 per night and 256 across four nights. FormatControl uses only S1 throughout.

| Arm | Seeds | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- | --- |
| Online | 11, 22, 33 | 64, 0, 0, 0 | 0, 64, 0, 0 | 0, 0, 64, 0 | 0, 0, 0, 64 |
| CE Replay (reservoir) | 11 | 64, 0, 0, 0 | 37, 27, 0, 0 | 24, 20, 20, 0 | 19, 11, 15, 19 |
| CE Replay (reservoir) | 22 | 64, 0, 0, 0 | 28, 36, 0, 0 | 18, 27, 19, 0 | 13, 21, 16, 14 |
| CE Replay (reservoir) | 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 19, 25, 20, 0 | 16, 16, 12, 20 |
| CE Replay (session-stratified) | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 22, 21, 21, 0 | 16, 16, 16, 16 |
| Sleep Uniform KL (reservoir) | 11 | 64, 0, 0, 0 | 37, 27, 0, 0 | 24, 20, 20, 0 | 19, 11, 15, 19 |
| Sleep Uniform KL (reservoir) | 22 | 64, 0, 0, 0 | 28, 36, 0, 0 | 18, 27, 19, 0 | 13, 21, 16, 14 |
| Sleep Uniform KL (reservoir) | 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 19, 25, 20, 0 | 16, 16, 12, 20 |
| Sleep Surprise-Gated KL (reservoir) | 11 | 64, 0, 0, 0 | 37, 27, 0, 0 | 24, 20, 20, 0 | 19, 11, 15, 19 |
| Sleep Surprise-Gated KL (reservoir) | 22 | 64, 0, 0, 0 | 28, 36, 0, 0 | 18, 27, 19, 0 | 13, 21, 16, 14 |
| Sleep Surprise-Gated KL (reservoir) | 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 19, 25, 20, 0 | 16, 16, 12, 20 |
| Sleep Origin-Anchored Uniform KL (stratified) | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 22, 21, 21, 0 | 16, 16, 16, 16 |
| Sleep Origin-Anchored Surprise-Gated KL (stratified) | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 22, 21, 21, 0 | 16, 16, 16, 16 |
| `ce_replay_recency_50_50` | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 16, 16, 32, 0 | 11, 11, 10, 32 |
| `sleep_origin_kl_recency_50_50` | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 16, 16, 32, 0 | 11, 11, 10, 32 |
| `sleep_dual_anchor_kl_recency_50_50` | 11, 22, 33 | 64, 0, 0, 0 | 32, 32, 0, 0 | 16, 16, 32, 0 | 11, 11, 10, 32 |
| FormatControl | 11, 22, 33 | 64, 0, 0, 0 | 64, 0, 0, 0 | 64, 0, 0, 0 | 64, 0, 0, 0 |

## Verification

The full matrix and the Night-2 resume matrix each completed 132 arm-nights at exactly 64 updates per night. Wrapper marker checks covered warmup, arrivals, and slow training and found zero leaks. All 132 night records matched across the uninterrupted and resumed runs after excluding durations. All 33 final checkpoint pairs had identical tensor names, dtypes, shapes, and raw payload bytes across 1,044 tensors, including the model, recurrent state, optimizer, and consolidation state.

```bash
mkdir -p runs
python -m pytest -q -p no:cacheprovider
python -m tmt.runtime.multisession --checkpoint-dir runs/full --output runs/full.json
python -m tmt.runtime.multisession --checkpoint-dir runs/split --through-night 2 --output runs/night2.json
python -m tmt.runtime.multisession --checkpoint-dir runs/split --resume --output runs/resumed.json
```
