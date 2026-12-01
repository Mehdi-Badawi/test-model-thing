# Four-night Meta-Titans consolidation results

## Compiled Titans and Scoped + Rolling-LwF Sleep KL

The compiled recurrence advances eight tokens at a time with exact-length remainders. Wake runs the fast recurrence alongside TMT0 working memory. Sleep and morning queries start with fresh state and keep Titans reads and writes disabled.

Both scoped arms update only the current entity embedding rows for 64 steps per night. The rolling arm uses frozen pre-night slow predictions on the shared entities' training queries. On those rows the student matches a mixture of 90% live-Wake and 10% pre-night probabilities. This gives the same student gradient as the corresponding weighted KL terms. The anchor adds no replay rows or optimizer steps. Its weight was fixed before running the five seeds.

```bash
python -m tmt titans-multisession scoped-results.json --seeds 11 22 33 44 55 \
  --arms sleep_kl_scoped sleep_kl_scoped_rolling_lwf
```

Morning evaluation uses four held-out wrapper pairs. The split audit covered all 46,080 pretraining episodes and 5,120 Wake/Sleep source rows in the paired comparison. The session entity IDs are disjoint from pretraining. The disjoint curriculum also checks that every session uses new entity IDs.

### Five-seed morning accuracy

N4 overall accuracy scores the latest value of each entity. The S3 revision columns score only the eight changed values. Those scores were identical at N3 and N4.

| Seed | N4 disjoint, both (%) | N4 shared, scoped (%) | N4 shared, rolling (%) | S3 revised, scoped (%) | S3 revised, rolling (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 98.44 | 92.86 | 87.50 | 62.50 | 25.00 |
| 22 | 98.44 | 91.07 | 89.29 | 50.00 | 37.50 |
| 33 | 65.62 | 64.29 | 64.29 | 62.50 | 62.50 |
| 44 | 92.19 | 85.71 | 85.71 | 62.50 | 62.50 |
| 55 | 92.19 | 83.93 | 83.93 | 37.50 | 37.50 |
| Mean ± SD | 89.38 ± 13.64 | 83.57 ± 11.39 | 82.14 ± 10.18 | 55.00 ± 11.18 | 45.00 ± 16.77 |

The 10% rolling anchor lowered paired revised-value accuracy by 10.00 percentage points and N4 shared overall accuracy by 1.43 points. It fell below the original three-seed 58.33% revision result. The disjoint arms produced identical reports because no rows received an anchor. Every one of the 80 arm-nights used exactly 64 slow updates. All 60 applicable untouched-prior checks measured exactly 0.0 maximum absolute logit drift.

### CPU wall time

The timing compared the seven original arms on seed 11 under both curricula. It included clipped pretraining, all four nights, CLI startup, and JSON output. Checkpoint writes were disabled.

```bash
git worktree add --detach ../titans-multisession-baseline 9ed8bc6
(cd ../titans-multisession-baseline && time env PYTHONPATH=src python -m tmt titans-multisession baseline.json --seeds 11)
time env PYTHONPATH=src python -m tmt titans-multisession compiled.json --seeds 11 \
  --arms wake_reset online ce_replay sleep_kl sleep_kl_anchor sleep_kl_scoped format_control
```

| Baseline | Compiled | Baseline / compiled |
| ---: | ---: | ---: |
| 70.76 s | 107.19 s | 0.6601× |

A reversed-order repeat timed the benchmark function directly with the compiler cache populated. It showed the same direction under higher shared CPU load. Wall times varied between comparisons.

| Phase | Baseline | Compiled | Baseline / compiled |
| --- | ---: | ---: | ---: |
| Clipped pretraining | 80.905 s | 102.087 s | 0.7925× |
| Four nights | 144.705 s | 225.166 s | 0.6427× |
| Total | 225.610 s | 327.253 s | 0.6894× |

### Numerical and checkpoint verification

The maximum absolute error against the original uncompiled recurrence was `4.76837158203e-7` across 825 compared tensors. The comparison included logits, recurrent state, loss, and gradients, with and without TMT0 working memory.

Checkpoint tests reject non-finite runtime, model, and optimizer tensors on save and load. An injected replacement failure left the previous checkpoint intact and cleaned up the temporary file.

With seed 11 and the default pretraining budget, a direct N2 run matched an N1 run followed by `--resume` through N2. The reports were byte-identical. All 816 saved tensors matched exactly and were finite across 16 checkpoints. All 16 saved fast matrices were zero.

```bash
python -m pytest -q -p no:cacheprovider
```

```text
........................................................................ [ 39%]
........................................................................ [ 79%]
......................................                                   [100%]
182 passed in 311.76s (0:05:11)
```

## Original uncompiled benchmark

The original [four-night protocol](../README.md#four-night-meta-titans-consolidation) at `9ed8bc6` used seeds 11, 22, and 33, 192 clipped pretraining updates of 48 episodes per seed, and 64 slow updates per night for each trained arm. Wake-only used zero slow updates. Each accuracy cell is the mean ± sample standard deviation across seeds. Queries reuse the same facts across four held-out wrapper pairs. Four-choice chance is 25%.

## Morning accuracy by historical session (%)

Each session is scored from its arrival onward. The S1 row in the shared curriculum continues to score the original S1 labels after S3 revises eight of them.

### Disjoint entities

| Arm | Session | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- | --- |
| Wake-only | S1 | 18.75 ± 10.83 | 18.75 ± 10.83 | 18.75 ± 10.83 | 18.75 ± 10.83 |
| Wake-only | S2 | — | 20.83 ± 3.61 | 20.83 ± 3.61 | 20.83 ± 3.61 |
| Wake-only | S3 | — | — | 20.83 ± 7.22 | 20.83 ± 7.22 |
| Wake-only | S4 | — | — | — | 29.17 ± 7.22 |
| Online slow update | S1 | 100.00 ± 0.00 | 89.06 ± 9.76 | 77.08 ± 2.39 | 59.38 ± 2.71 |
| Online slow update | S2 | — | 94.79 ± 3.61 | 88.02 ± 9.92 | 77.60 ± 14.85 |
| Online slow update | S3 | — | — | 87.50 ± 7.16 | 86.46 ± 10.64 |
| Online slow update | S4 | — | — | — | 83.33 ± 11.83 |
| CE Replay | S1 | 100.00 ± 0.00 | 97.40 ± 4.51 | 94.27 ± 6.31 | 98.44 ± 2.71 |
| CE Replay | S2 | — | 96.35 ± 1.80 | 97.40 ± 4.51 | 100.00 ± 0.00 |
| CE Replay | S3 | — | — | 88.54 ± 11.73 | 98.96 ± 1.80 |
| CE Replay | S4 | — | — | — | 89.58 ± 10.97 |
| Unrestricted Sleep KL | S1 | 59.38 ± 17.61 | 52.08 ± 10.97 | 55.73 ± 24.92 | 48.96 ± 14.52 |
| Unrestricted Sleep KL | S2 | — | 63.54 ± 15.81 | 65.10 ± 21.95 | 61.98 ± 28.36 |
| Unrestricted Sleep KL | S3 | — | — | 55.21 ± 26.90 | 50.52 ± 17.14 |
| Unrestricted Sleep KL | S4 | — | — | — | 53.65 ± 20.81 |
| Sleep KL + Prior Replay Anchor | S1 | 59.38 ± 17.61 | 70.83 ± 29.91 | 71.88 ± 26.65 | 65.10 ± 23.87 |
| Sleep KL + Prior Replay Anchor | S2 | — | 59.38 ± 27.47 | 58.33 ± 17.56 | 69.79 ± 22.61 |
| Sleep KL + Prior Replay Anchor | S3 | — | — | 55.21 ± 7.86 | 54.69 ± 12.40 |
| Sleep KL + Prior Replay Anchor | S4 | — | — | — | 58.33 ± 13.01 |
| Scoped Entity-Embedding Sleep KL | S1 | 85.42 ± 25.26 | 85.42 ± 25.26 | 85.42 ± 25.26 | 85.42 ± 25.26 |
| Scoped Entity-Embedding Sleep KL | S2 | — | 81.25 ± 32.48 | 81.25 ± 32.48 | 81.25 ± 32.48 |
| Scoped Entity-Embedding Sleep KL | S3 | — | — | 87.50 ± 10.83 | 87.50 ± 10.83 |
| Scoped Entity-Embedding Sleep KL | S4 | — | — | — | 95.83 ± 7.22 |
| FormatControl | S1 | 21.88 ± 1.56 | 98.96 ± 1.80 | 100.00 ± 0.00 | 99.48 ± 0.90 |
| FormatControl | S2 | — | 26.56 ± 9.76 | 27.08 ± 14.09 | 25.52 ± 17.21 |
| FormatControl | S3 | — | — | 21.35 ± 10.64 | 26.56 ± 10.94 |
| FormatControl | S4 | — | — | — | 22.92 ± 3.25 |

### Shared entities with S3 revisions

| Arm | Session | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- | --- |
| Wake-only | S1 | 18.75 ± 10.83 | 18.75 ± 10.83 | 18.75 ± 10.83 | 18.75 ± 10.83 |
| Wake-only | S2 | — | 20.83 ± 3.61 | 20.83 ± 3.61 | 20.83 ± 3.61 |
| Wake-only | S3 | — | — | 27.08 ± 3.61 | 27.08 ± 3.61 |
| Wake-only | S4 | — | — | — | 29.17 ± 7.22 |
| Online slow update | S1 | 100.00 ± 0.00 | 89.06 ± 9.76 | 7.81 ± 6.81 | 21.88 ± 10.25 |
| Online slow update | S2 | — | 94.79 ± 3.61 | 44.27 ± 17.77 | 46.35 ± 5.02 |
| Online slow update | S3 | — | — | 92.71 ± 8.88 | 64.06 ± 12.79 |
| Online slow update | S4 | — | — | — | 79.69 ± 23.12 |
| CE Replay | S1 | 100.00 ± 0.00 | 97.40 ± 4.51 | 82.29 ± 0.90 | 81.77 ± 8.02 |
| CE Replay | S2 | — | 96.35 ± 1.80 | 97.92 ± 3.61 | 100.00 ± 0.00 |
| CE Replay | S3 | — | — | 65.62 ± 4.13 | 67.19 ± 9.76 |
| CE Replay | S4 | — | — | — | 92.71 ± 12.63 |
| Unrestricted Sleep KL | S1 | 59.38 ± 17.61 | 52.08 ± 10.97 | 45.83 ± 24.02 | 47.40 ± 28.36 |
| Unrestricted Sleep KL | S2 | — | 63.54 ± 15.81 | 61.98 ± 14.18 | 57.29 ± 26.44 |
| Unrestricted Sleep KL | S3 | — | — | 42.71 ± 11.93 | 42.71 ± 16.56 |
| Unrestricted Sleep KL | S4 | — | — | — | 49.48 ± 18.51 |
| Sleep KL + Prior Replay Anchor | S1 | 59.38 ± 17.61 | 70.83 ± 29.91 | 59.90 ± 25.40 | 63.54 ± 22.77 |
| Sleep KL + Prior Replay Anchor | S2 | — | 59.38 ± 27.47 | 68.75 ± 15.07 | 64.58 ± 19.78 |
| Sleep KL + Prior Replay Anchor | S3 | — | — | 48.44 ± 2.71 | 40.10 ± 4.51 |
| Sleep KL + Prior Replay Anchor | S4 | — | — | — | 59.38 ± 15.86 |
| Scoped Entity-Embedding Sleep KL | S1 | 85.42 ± 25.26 | 85.42 ± 25.26 | 64.58 ± 13.01 | 64.58 ± 13.01 |
| Scoped Entity-Embedding Sleep KL | S2 | — | 81.25 ± 32.48 | 81.25 ± 32.48 | 81.25 ± 32.48 |
| Scoped Entity-Embedding Sleep KL | S3 | — | — | 68.75 ± 6.25 | 68.75 ± 6.25 |
| Scoped Entity-Embedding Sleep KL | S4 | — | — | — | 95.83 ± 7.22 |
| FormatControl | S1 | 21.88 ± 1.56 | 98.96 ± 1.80 | 100.00 ± 0.00 | 99.48 ± 0.90 |
| FormatControl | S2 | — | 26.56 ± 9.76 | 27.08 ± 14.09 | 25.52 ± 17.21 |
| FormatControl | S3 | — | — | 10.42 ± 3.93 | 11.98 ± 5.49 |
| FormatControl | S4 | — | — | — | 22.92 ± 3.25 |

## Morning accuracy on the latest value for every observed entity (%)

This metric gives each entity equal weight. After the S3 revisions, it uses the revised label for each of the eight repeated entities.

### Disjoint entities

| Arm | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- |
| Wake-only | 18.75 ± 10.83 | 19.79 ± 7.22 | 20.14 ± 6.36 | 22.40 ± 6.51 |
| Online slow update | 100.00 ± 0.00 | 91.93 ± 6.64 | 84.20 ± 5.00 | 76.69 ± 9.03 |
| CE Replay | 100.00 ± 0.00 | 96.88 ± 2.82 | 93.40 ± 6.08 | 96.74 ± 3.32 |
| Unrestricted Sleep KL | 59.38 ± 17.61 | 57.81 ± 13.00 | 58.68 ± 23.44 | 53.78 ± 19.40 |
| Sleep KL + Prior Replay Anchor | 59.38 ± 17.61 | 65.10 ± 28.01 | 61.81 ± 16.61 | 61.98 ± 17.61 |
| Scoped Entity-Embedding Sleep KL | 85.42 ± 25.26 | 83.33 ± 28.87 | 84.72 ± 22.85 | 87.50 ± 18.94 |
| FormatControl | 21.88 ± 1.56 | 62.76 ± 5.54 | 49.48 ± 1.88 | 43.62 ± 1.63 |

### Shared entities

| Arm | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- |
| Wake-only | 18.75 ± 10.83 | 19.79 ± 7.22 | 22.50 ± 2.50 | 24.40 ± 3.72 |
| Online slow update | 100.00 ± 0.00 | 91.93 ± 6.64 | 57.92 ± 11.36 | 58.78 ± 9.38 |
| CE Replay | 100.00 ± 0.00 | 96.88 ± 2.82 | 85.42 ± 1.30 | 88.54 ± 6.35 |
| Unrestricted Sleep KL | 59.38 ± 17.61 | 57.81 ± 13.00 | 53.75 ± 11.41 | 50.45 ± 19.46 |
| Sleep KL + Prior Replay Anchor | 59.38 ± 17.61 | 65.10 ± 28.01 | 61.67 ± 11.83 | 57.44 ± 13.79 |
| Scoped Entity-Embedding Sleep KL | 85.42 ± 25.26 | 83.33 ± 28.87 | 77.50 ± 19.53 | 82.74 ± 16.01 |
| FormatControl | 21.88 ± 1.56 | 62.76 ± 5.54 | 35.00 ± 4.10 | 31.55 ± 2.87 |

Scoped Sleep KL led the KL arms on N4 in both curricula. CE Replay led overall on latest-value accuracy and scored 36.46% on the eight revised values on N4, where it continued replaying both historical labels.

## Shared-entity revisions

The eight revised entities use identical morning prompts for the original and revised labels. The same argmax prediction is scored against both labels. These numbers measure replacement of an old value under a fixed prompt.

| Arm | Before N3 original (%) | Before N3 revised (%) | N3 original (%) | N3 revised (%) | N4 original (%) | N4 revised (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Wake-only | 20.83 ± 14.43 | 33.33 ± 19.09 | 20.83 ± 14.43 | 33.33 ± 19.09 | 20.83 ± 14.43 | 33.33 ± 19.09 |
| Online slow update | 90.62 ± 13.62 | 0.00 ± 0.00 | 0.00 ± 0.00 | 98.96 ± 1.80 | 12.50 ± 11.27 | 51.04 ± 25.26 |
| CE Replay | 95.83 ± 7.22 | 0.00 ± 0.00 | 64.58 ± 1.80 | 35.42 ± 1.80 | 63.54 ± 16.04 | 36.46 ± 16.04 |
| Unrestricted Sleep KL | 43.75 ± 10.83 | 22.92 ± 9.55 | 32.29 ± 18.31 | 34.38 ± 11.27 | 40.62 ± 35.22 | 30.21 ± 14.77 |
| Sleep KL + Prior Replay Anchor | 66.67 ± 36.22 | 13.54 ± 20.81 | 45.83 ± 25.45 | 38.54 ± 12.63 | 53.12 ± 19.52 | 26.04 ± 1.80 |
| Scoped Entity-Embedding Sleep KL | 83.33 ± 28.87 | 12.50 ± 21.65 | 41.67 ± 7.22 | 58.33 ± 7.22 | 41.67 ± 7.22 | 58.33 ± 7.22 |
| FormatControl | 100.00 ± 0.00 | 0.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 98.96 ± 1.80 | 1.04 ± 1.80 |

| Arm | N3 revised logit drift | N4 revised logit drift |
| --- | --- | --- |
| Wake-only | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Online slow update | 36.49 ± 8.12 | 30.56 ± 9.88 |
| CE Replay | 31.27 ± 4.20 | 17.07 ± 7.21 |
| Unrestricted Sleep KL | 7.99 ± 6.37 | 5.24 ± 3.24 |
| Sleep KL + Prior Replay Anchor | 2.79 ± 0.84 | 2.46 ± 1.16 |
| Scoped Entity-Embedding Sleep KL | 3.41 ± 2.46 | 0.00 ± 0.00 |
| FormatControl | 43.08 ± 14.44 | 45.30 ± 3.11 |

Scoped Sleep KL changed revised entities by a mean maximum absolute logit shift of 3.41 on N3. Revised-value accuracy moved from 12.50% before N3 to 58.33% after N3 and 58.33% after N4. Original-value accuracy moved from 83.33% before N3 to 41.67% after N3. The pre-N3 live teacher scored 55.21% on the revised values using training wrappers. Maximum full-vocabulary logit drift for untouched prior entities was exactly 0.0 on every applicable night and seed in both curricula. The revised entities also had zero drift on N4, when S4 trained different embeddings.

## Current-session gain from before to after each night (pp)

### Disjoint entities

| Arm | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- |
| Wake-only | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Online slow update | 81.25 ± 10.83 | 71.88 ± 7.16 | 60.94 ± 2.71 | 53.12 ± 12.20 |
| CE Replay | 81.25 ± 10.83 | 73.44 ± 9.76 | 67.19 ± 10.94 | 58.85 ± 12.63 |
| Unrestricted Sleep KL | 40.62 ± 25.15 | 48.44 ± 14.91 | 29.17 ± 21.89 | 26.56 ± 21.71 |
| Sleep KL + Prior Replay Anchor | 40.62 ± 25.15 | 44.27 ± 24.82 | 27.60 ± 0.90 | 25.52 ± 3.25 |
| Scoped Entity-Embedding Sleep KL | 66.67 ± 21.95 | 60.42 ± 30.83 | 66.67 ± 3.61 | 66.67 ± 7.22 |
| FormatControl | 3.12 ± 9.50 | -1.56 ± 8.70 | -7.81 ± 3.12 | -3.12 ± 8.70 |

### Shared entities

| Arm | N1 | N2 | N3 | N4 |
| --- | --- | --- | --- | --- |
| Wake-only | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Online slow update | 81.25 ± 10.83 | 71.88 ± 7.16 | 77.60 ± 7.22 | 56.77 ± 22.77 |
| CE Replay | 81.25 ± 10.83 | 73.44 ± 9.76 | 53.65 ± 3.25 | 63.02 ± 19.54 |
| Unrestricted Sleep KL | 40.62 ± 25.15 | 48.44 ± 14.91 | 21.35 ± 14.85 | 16.15 ± 12.73 |
| Sleep KL + Prior Replay Anchor | 40.62 ± 25.15 | 44.27 ± 24.82 | 30.21 ± 8.88 | 29.17 ± 10.64 |
| Scoped Entity-Embedding Sleep KL | 66.67 ± 21.95 | 60.42 ± 30.83 | 52.08 ± 9.55 | 66.67 ± 7.22 |
| FormatControl | 3.12 ± 9.50 | -1.56 ± 8.70 | -2.08 ± 3.25 | -3.12 ± 8.70 |

## Verification

```bash
python -m pytest -q -p no:cacheprovider
```

```text
........................................................................ [ 60%]
...............................................                          [100%]
119 passed in 119.88s (0:01:59)
```

```bash
python -m tmt titans-multisession direct.json --seeds 11 --through-night 2 --checkpoint-dir direct-checkpoints
python -m tmt titans-multisession night-1.json --seeds 11 --through-night 1 --checkpoint-dir split-checkpoints
python -m tmt titans-multisession resumed.json --seeds 11 --through-night 2 --checkpoint-dir split-checkpoints --resume
```

With seed 11 and the default pretraining budget, a direct N1–N2 CLI run matched an N1 run followed by `--resume` through N2. JSON reports matched byte for byte. All 714 model, optimizer, and runtime tensors matched exactly across 14 checkpoints. Every checkpointed fast matrix was zero. Tests instrumented the actual pretraining, Wake, Sleep, and morning paths to check wrapper isolation and fresh morning state. Rollback tests verified exact restoration after non-finite optimizer updates and rejected non-finite replay targets.
