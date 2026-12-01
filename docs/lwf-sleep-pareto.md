# LwF sleep replay and four-night drift

The experiment starts from `ff012d97c732a81ffa98c15f498a167523ddb849`. The dev sweep selected `beta_anchor = 4.0` and `T = 0.5` on seeds 11, 22, and 33. Commit `e1a2925c0b3593aac66ca86272a9ad09c41cc472` froze the balance before the single held-out run on seeds 44, 55, 66, 77, and 88. Hybrid uses the same balance.

## Protocol

- Each seed starts from the same pretrained slow model and optimizer state across arms. The model trains on eight scoped facts in session A. Each new session has eight facts, with four subjects shared with the preceding session and their labels reversed under a distinct scope. N1 through N4 introduce scopes B through E. Each arm takes exactly 64 slow optimizer updates per session, or 256 across the drift probe.
- Full replay uses a 64-episode reservoir and carries it across sessions. FormatControl spends its entire budget on the captured A reservoir. Each capped arm uses a six-episode prior reservoir and replays each prior episode once alongside 58 current episodes. Those three arms share the same schedules. Hybrid rolls its capped reservoir forward over all observations. Buffer-free arms have no prior episode storage. Buffer-free sleep builds a fresh reservoir for the current session and discards it after sleep.
- Sleep uses CE and wake-teacher KL at weight 0.5. Raw-only and full Sleep KL use the episode's arrival KL at weight 0.25. The tuned arms use frozen-model KL scaled by beta times T squared, with both distributions softened at T. The tuned buffer-free arm evaluates its frozen teacher on current episodes. Hybrid also evaluates it on replayed prior episodes. Plain LwF uses weight 1 and T = 1. Origin anchors are captured before N1 and reused across nights. Rolling Plain LwF replaces its anchor before every night.
- Prior buffer bytes count the stored token and FP16 logit tensors at the start of each session. Each episode occupies 1,052 B. The 10% ceiling of the 67,328 B full payload is 6,732.8 B. Six whole episodes occupy 6,312 B, or 9.375%. Anchor bytes count the frozen slow weights. The current-session wake buffer and fast residual are excluded from these two columns.
- Prior recall averages factual accuracy across all earlier scopes. New recall measures the current scope. Recall compares the two candidate labels under a scoring-only wrapper. Format confidence is the mean probability of the final period across all seen scopes. The wrapper is absent from training, wake, replay, and teacher contexts.
- Tables show means and sample standard deviations across seeds. Wall seconds cover arm-specific setup, wake, slow updates, and any retention for the next session. They exclude shared pretraining, model copying, and scoring. The experiments run locally with synthetic examples and zero LLM API calls.

To reproduce the experiment with TMT installed, run the following commands. The dev stage emits one JSON line per candidate and a final selection line. The frozen stages emit one JSON line per seed.

```bash
python -m tmt.runtime.lwf_sleep_benchmark dev
python -m tmt.runtime.lwf_sleep_benchmark held-out
python -m tmt.runtime.lwf_sleep_benchmark drift
python -m pytest -q -p no:cacheprovider
```

## Dev sweep

The ranking maximizes the lower of mean prior and mean new recall, then the average of those means, then the smaller beta and the temperature closest to 1. Each setting uses three seeds.

Every dev candidate used 0 B of prior episodes, a 26,420 B frozen anchor, and 64 slow updates per seed.

| Beta | T | Prior % | New % | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0.5 | 27.083 ± 13.010 | 95.833 ± 7.217 | 96.883 ± 4.742 | 0.528 ± 0.005 |
| 0.25 | 1 | 25.000 ± 12.500 | 97.917 ± 3.608 | 97.739 ± 3.286 | 0.532 ± 0.009 |
| 0.25 | 2 | 47.917 ± 3.608 | 85.417 ± 3.608 | 99.946 ± 0.058 | 0.527 ± 0.005 |
| 1 | 0.5 | 41.667 ± 26.021 | 83.333 ± 14.434 | 96.903 ± 4.718 | 0.525 ± 0.002 |
| 1 | 1 | 45.833 ± 7.217 | 85.417 ± 13.010 | 98.991 ± 0.800 | 0.526 ± 0.006 |
| 1 | 2 | 79.167 ± 26.021 | 62.500 ± 12.500 | 99.852 ± 0.238 | 0.525 ± 0.003 |
| 2 | 0.5 | 37.500 ± 21.651 | 83.333 ± 14.434 | 97.066 ± 3.795 | 0.521 ± 0.000 |
| 2 | 1 | 66.667 ± 19.094 | 62.500 ± 12.500 | 98.308 ± 1.244 | 0.537 ± 0.022 |
| 2 | 2 | 91.667 ± 14.434 | 45.833 ± 26.021 | 99.831 ± 0.186 | 0.541 ± 0.017 |
| **4** | **0.5** | 66.667 ± 26.021 | 66.667 ± 7.217 | 98.829 ± 1.355 | 0.525 ± 0.004 |
| 4 | 1 | 81.250 ± 22.535 | 41.667 ± 7.217 | 96.515 ± 3.527 | 0.525 ± 0.007 |
| 4 | 2 | 87.500 ± 21.651 | 37.500 ± 6.250 | 99.684 ± 0.478 | 0.527 ± 0.001 |
| 8 | 0.5 | 87.500 ± 12.500 | 41.667 ± 7.217 | 94.178 ± 3.901 | 0.526 ± 0.003 |
| 8 | 1 | 83.333 ± 7.217 | 33.333 ± 7.217 | 99.321 ± 0.871 | 0.537 ± 0.010 |
| 8 | 2 | 83.333 ± 28.868 | 43.750 ± 6.250 | 99.977 ± 0.024 | 0.533 ± 0.012 |
| 16 | 0.5 | 87.500 ± 12.500 | 33.333 ± 7.217 | 94.161 ± 5.933 | 0.525 ± 0.004 |
| 16 | 1 | 95.833 ± 7.217 | 29.167 ± 7.217 | 100.000 ± 0.000 | 0.525 ± 0.004 |
| 16 | 2 | 83.333 ± 7.217 | 29.167 ± 9.547 | 99.789 ± 0.363 | 0.545 ± 0.025 |
| 32 | 0.5 | 91.667 ± 14.434 | 29.167 ± 7.217 | 95.141 ± 3.809 | 0.532 ± 0.007 |
| 32 | 1 | 81.250 ± 18.750 | 35.417 ± 18.042 | 98.382 ± 2.800 | 0.545 ± 0.032 |
| 32 | 2 | 91.667 ± 14.434 | 31.250 ± 6.250 | 99.902 ± 0.107 | 0.525 ± 0.004 |

## Held-out comparison

Hybrid Pareto-dominated full-buffer Sleep KL on the two recall means. It tied prior recall at 75.00% and gained 6.25 percentage points on new recall. Hybrid used 32,732 B of prior and anchor payload combined, 51.4% less than full Sleep KL. Full Sleep KL had higher mean format confidence and lower mean wall time. Tuned buffer-free sleep tied full Sleep KL on prior recall and lagged by 8.75 points on new recall. Plain LwF exceeded both full Sleep KL recall means by 2.50 and 7.50 points and had the highest prior and new recall among the anchored arms.

| Arm | Prior buffer B | Anchor B | Prior % | New % | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 0 | 0 | 21.250 ± 17.455 | 100.000 ± 0.000 | 99.950 ± 0.065 | 0.130 ± 0.003 |
| Plain LwF (origin) | 0 | 26,420 | 77.500 ± 5.590 | 68.750 ± 6.250 | 99.856 ± 0.198 | 0.382 ± 0.003 |
| Tuned Buffer-Free LwF-Sleep | 0 | 26,420 | 75.000 ± 8.839 | 52.500 ± 10.458 | 99.606 ± 0.557 | 0.517 ± 0.006 |
| 10%-Buffer Raw-Only Sleep KL | 6,312 | 0 | 42.500 ± 12.022 | 85.000 ± 5.590 | 99.454 ± 0.790 | 0.546 ± 0.003 |
| 10%-Buffer CE Replay | 6,312 | 0 | 31.250 ± 9.882 | 90.000 ± 9.479 | 99.848 ± 0.142 | 0.346 ± 0.005 |
| 10%-Buffer Hybrid LwF-Sleep | 6,312 | 26,420 | 75.000 ± 17.678 | 67.500 ± 14.252 | 99.772 ± 0.215 | 0.624 ± 0.003 |
| Sleep Uniform KL (100%) | 67,328 | 0 | 75.000 ± 19.764 | 61.250 ± 16.771 | 99.908 ± 0.134 | 0.551 ± 0.006 |
| FormatControl | 67,328 | 0 | 100.000 ± 0.000 | 30.000 ± 8.149 | 99.930 ± 0.112 | 0.554 ± 0.012 |

## Four-night drift probe

On N4, Hybrid reached 64.58% prior and 91.67% new recall. Full Sleep KL reached 63.54% prior and 72.92% new recall. Tuned buffer-free sleep reached 65.10% prior and 81.25% new recall. Hybrid recalled all origin facts on N4, while mean recall across all earlier sessions fell from 70.83% at N1 to 64.58% at N4. The capped buffer therefore preserved the origin at the final boundary while earlier-session forgetting persisted.

Neither Plain LwF variant nor tuned buffer-free sleep showed a monotonic decline on the origin. Rolling Plain LwF dipped to 50.00% origin recall at N3 and rebounded to 95.83% at N4. Alternating labels make the shared subjects agree with the origin on even nights, so a rebound on A alone is insufficient evidence of retention across scopes. The three drift seeds also served as dev seeds.

| Arm | Night | Prior buffer B | Anchor B | Prior % | New % | Origin A % | Format % | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | N1 | 0 | 0 | 25.000 ± 12.500 | 100.000 ± 0.000 | 25.000 ± 12.500 | 99.874 ± 0.151 | 0.132 ± 0.002 |
| Online | N2 | 0 | 0 | 66.667 ± 3.608 | 100.000 ± 0.000 | 87.500 ± 12.500 | 99.445 ± 0.716 | 0.129 ± 0.001 |
| Online | N3 | 0 | 0 | 56.250 ± 13.010 | 100.000 ± 0.000 | 33.333 ± 14.434 | 99.626 ± 0.555 | 0.129 ± 0.002 |
| Online | N4 | 0 | 0 | 70.833 ± 3.608 | 100.000 ± 0.000 | 87.500 ± 12.500 | 99.735 ± 0.196 | 0.127 ± 0.001 |
| Plain LwF (origin) | N1 | 0 | 26,420 | 66.667 ± 26.021 | 62.500 ± 12.500 | 66.667 ± 26.021 | 99.314 ± 0.358 | 0.389 ± 0.007 |
| Plain LwF (origin) | N2 | 0 | 26,420 | 71.875 ± 5.413 | 91.667 ± 7.217 | 95.833 ± 7.217 | 99.915 ± 0.030 | 0.380 ± 0.005 |
| Plain LwF (origin) | N3 | 0 | 26,420 | 66.667 ± 11.024 | 72.917 ± 3.608 | 66.667 ± 20.091 | 99.800 ± 0.061 | 0.375 ± 0.005 |
| Plain LwF (origin) | N4 | 0 | 26,420 | 64.063 ± 4.688 | 97.917 ± 3.608 | 81.250 ± 27.243 | 99.662 ± 0.176 | 0.377 ± 0.001 |
| Plain LwF (rolling) | N1 | 0 | 26,420 | 66.667 ± 26.021 | 62.500 ± 12.500 | 66.667 ± 26.021 | 99.314 ± 0.358 | 0.380 ± 0.007 |
| Plain LwF (rolling) | N2 | 0 | 26,420 | 69.792 ± 4.774 | 93.750 ± 6.250 | 91.667 ± 7.217 | 99.583 ± 0.135 | 0.377 ± 0.003 |
| Plain LwF (rolling) | N3 | 0 | 26,420 | 59.722 ± 8.674 | 97.917 ± 3.608 | 50.000 ± 0.000 | 99.733 ± 0.111 | 0.380 ± 0.001 |
| Plain LwF (rolling) | N4 | 0 | 26,420 | 68.229 ± 6.315 | 100.000 ± 0.000 | 95.833 ± 7.217 | 99.750 ± 0.077 | 0.381 ± 0.002 |
| Tuned Buffer-Free LwF-Sleep | N1 | 0 | 26,420 | 66.667 ± 26.021 | 66.667 ± 7.217 | 66.667 ± 26.021 | 98.829 ± 1.355 | 0.515 ± 0.002 |
| Tuned Buffer-Free LwF-Sleep | N2 | 0 | 26,420 | 70.833 ± 3.608 | 81.250 ± 6.250 | 95.833 ± 7.217 | 96.742 ± 4.156 | 0.511 ± 0.008 |
| Tuned Buffer-Free LwF-Sleep | N3 | 0 | 26,420 | 60.417 ± 6.250 | 50.000 ± 21.651 | 72.917 ± 3.608 | 99.393 ± 0.049 | 0.518 ± 0.002 |
| Tuned Buffer-Free LwF-Sleep | N4 | 0 | 26,420 | 65.104 ± 5.023 | 81.250 ± 6.250 | 95.833 ± 7.217 | 99.564 ± 0.107 | 0.523 ± 0.006 |
| 10%-Buffer Hybrid LwF-Sleep | N1 | 6,312 | 26,420 | 70.833 ± 28.868 | 58.333 ± 7.217 | 70.833 ± 28.868 | 86.437 ± 21.223 | 0.627 ± 0.005 |
| 10%-Buffer Hybrid LwF-Sleep | N2 | 6,312 | 26,420 | 64.583 ± 13.010 | 79.167 ± 14.434 | 91.667 ± 14.434 | 99.724 ± 0.062 | 0.515 ± 0.002 |
| 10%-Buffer Hybrid LwF-Sleep | N3 | 6,312 | 26,420 | 64.583 ± 7.512 | 58.333 ± 14.434 | 75.000 ± 12.500 | 99.540 ± 0.328 | 0.524 ± 0.006 |
| 10%-Buffer Hybrid LwF-Sleep | N4 | 6,312 | 26,420 | 64.583 ± 4.774 | 91.667 ± 7.217 | 100.000 ± 0.000 | 99.526 ± 0.477 | 0.549 ± 0.056 |
| CE Replay (100%) | N1 | 67,328 | 0 | 62.500 ± 12.500 | 62.500 ± 12.500 | 62.500 ± 12.500 | 98.909 ± 1.681 | 0.357 ± 0.018 |
| CE Replay (100%) | N2 | 67,328 | 0 | 69.792 ± 6.505 | 75.000 ± 33.072 | 91.667 ± 14.434 | 99.951 ± 0.035 | 0.241 ± 0.006 |
| CE Replay (100%) | N3 | 67,328 | 0 | 70.139 ± 3.182 | 47.917 ± 3.608 | 72.917 ± 9.547 | 99.984 ± 0.014 | 0.242 ± 0.007 |
| CE Replay (100%) | N4 | 67,328 | 0 | 64.583 ± 5.916 | 64.583 ± 23.662 | 79.167 ± 14.434 | 99.991 ± 0.010 | 0.236 ± 0.004 |
| Sleep Uniform KL (100%) | N1 | 67,328 | 0 | 79.167 ± 7.217 | 62.500 ± 12.500 | 79.167 ± 7.217 | 99.748 ± 0.315 | 0.552 ± 0.001 |
| Sleep Uniform KL (100%) | N2 | 67,328 | 0 | 68.750 ± 6.250 | 70.833 ± 19.094 | 87.500 ± 12.500 | 98.590 ± 1.855 | 0.442 ± 0.001 |
| Sleep Uniform KL (100%) | N3 | 67,328 | 0 | 70.833 ± 4.167 | 43.750 ± 6.250 | 89.583 ± 3.608 | 99.261 ± 0.875 | 0.449 ± 0.009 |
| Sleep Uniform KL (100%) | N4 | 67,328 | 0 | 63.542 ± 1.804 | 72.917 ± 9.547 | 87.500 ± 12.500 | 98.738 ± 1.697 | 0.453 ± 0.023 |

### Recall by scope after N4

| Arm | A % | B % | C % | D % | E % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Online | 87.500 ± 12.500 | 45.833 ± 7.217 | 100.000 ± 0.000 | 50.000 ± 0.000 | 100.000 ± 0.000 |
| Plain LwF (origin) | 81.250 ± 27.243 | 47.917 ± 3.608 | 87.500 ± 12.500 | 39.583 ± 3.608 | 97.917 ± 3.608 |
| Plain LwF (rolling) | 95.833 ± 7.217 | 37.500 ± 12.500 | 87.500 ± 12.500 | 52.083 ± 3.608 | 100.000 ± 0.000 |
| Tuned Buffer-Free LwF-Sleep | 95.833 ± 7.217 | 39.583 ± 9.547 | 87.500 ± 12.500 | 37.500 ± 12.500 | 81.250 ± 6.250 |
| 10%-Buffer Hybrid LwF-Sleep | 100.000 ± 0.000 | 41.667 ± 14.434 | 83.333 ± 7.217 | 33.333 ± 7.217 | 91.667 ± 7.217 |
| CE Replay (100%) | 79.167 ± 14.434 | 64.583 ± 15.729 | 62.500 ± 33.072 | 52.083 ± 9.547 | 64.583 ± 23.662 |
| Sleep Uniform KL (100%) | 87.500 ± 12.500 | 58.333 ± 14.434 | 66.667 ± 14.434 | 41.667 ± 14.434 | 72.917 ± 9.547 |

## Verification

```text
........................................................................ [ 57%]
......................................................                   [100%]
126 passed in 36.11s
```
