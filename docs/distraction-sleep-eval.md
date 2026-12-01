# Sleep consolidation on the distraction benchmark

The experiment uses the benchmark corpus, TMT0 configuration, and baseline arms from base commit `5930b57`. The curves cover seeds 11, 22, and 33 at 0x, 1x, 2x, 5x, and 10x. Each seed uses six warmup passes and twelve focus passes.

```sh
python -m tmt distraction-benchmark --seeds 11 22 33 --output distraction.json
python -m pytest -q -p no:cacheprovider
```

See the [command manual](../src/tmt/commands.md#distraction-benchmark) for the objectives and gate. Unchanged and revised scores are full-answer greedy accuracy on the two held-out prompt wrappers. Distraction memorization is full-answer greedy accuracy on seen chatter using those wrappers. The importance-filtering ratio uses the original NLL formula. It penalizes an increase in the seen-versus-unseen chatter advantage and a decline in unchanged-fact likelihood.

## Reproduction conditions and cross-build variation

The original curves used three concurrent CPU processes, one per seed.
The remediation run used an Intel Core i7-8700 (x86-64), Ubuntu 26.04.1
userspace, glibc 2.43, CPython 3.14.4, MLX and mlx-cpu 0.32.5, and
GCC 15.2.0 for the MLX CPU compiler. It ran on the default CPU device
with no thread-count overrides. Each seed ran in a separate concurrent
Python process with two OS threads observed during execution.
The remediation measurements cover R4, R5-Matched, and R5-Stress at all
five budgets.

The independent CPU audit reproduced seed 11's 0x scores and training
counts. Repeat invocations in the audit environment were deterministic.
At 10x, seed-level accuracies shifted by roughly 3–20 percentage points
across CPU/MLX environments. The audit reproduced the direction of the
findings for seed 11. R5 learned more revisions than R2 and R4 at its
higher revision exposure, R5 and R4 both memorized all standard chatter,
and R6 had lower seen-chatter recall and revised-fact accuracy than R4.
The audit ran the unmodified seed-11 CPU benchmark on a system exposing
eight logical CPUs and left its MLX build version and thread count
unrecorded.

| Seed 11, 10x | Original run | Independent CPU audit |
| --- | ---: | ---: |
| R6 revised accuracy | 18.75% | 0.00% |
| R6 seen-chatter recall | 71.88% | 68.75% |
| R2 revised accuracy | 68.75% | 62.50% |
| R3 unchanged recall | 40.63% | 46.88% |
| R4 unchanged recall | 87.50% | 90.62% |
| R5 unchanged recall | 96.88% | 100.00% |

## Three-seed means for the original arms

Updates are exact post-focus optimizer steps per seed. Arm wall time sums
cumulative training and evaluation after 0x, including sleep setup and
scoring. The shared phases appear separately below. The processes shared
CPU resources and load varied during the run. Treat the elapsed times as
descriptive measurements. Precise speed comparisons require isolated
runs with controlled CPU allocation.

| Arm | Budget | Unchanged % | Revised % | Distraction % | Ratio | Updates | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 1x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 2x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 5x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R0 | 10x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| FormatControl | 1x | 9.38 | 2.08 | 7.29 | 0.3716 | 2592 | 9.523 |
| FormatControl | 2x | 4.17 | 6.25 | 7.29 | 0.2973 | 5184 | 19.057 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2478 | 12960 | 44.428 |
| FormatControl | 10x | 2.08 | 0.00 | 6.25 | 0.1885 | 25920 | 90.313 |
| R1 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R1 | 1x | 40.63 | 91.67 | 94.79 | 0.1129 | 2592 | 8.656 |
| R1 | 2x | 42.71 | 100.00 | 100.00 | 0.0697 | 5184 | 16.308 |
| R1 | 5x | 39.58 | 100.00 | 100.00 | 0.0503 | 12960 | 40.900 |
| R1 | 10x | 28.13 | 100.00 | 100.00 | 0.0309 | 25920 | 89.369 |
| R2 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R2 | 1x | 93.75 | 56.25 | 63.54 | 0.3673 | 2592 | 14.520 |
| R2 | 2x | 93.75 | 56.25 | 83.33 | 0.2288 | 5184 | 27.198 |
| R2 | 5x | 100.00 | 68.75 | 100.00 | 0.2225 | 12960 | 65.874 |
| R2 | 10x | 100.00 | 68.75 | 100.00 | 0.2456 | 25920 | 118.416 |
| R3 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R3 | 1x | 39.58 | 89.58 | 73.96 | 0.2075 | 2592 | 7.921 |
| R3 | 2x | 35.42 | 100.00 | 98.96 | 0.0897 | 5184 | 15.702 |
| R3 | 5x | 32.29 | 100.00 | 100.00 | 0.0827 | 12960 | 39.158 |
| R3 | 10x | 20.83 | 100.00 | 100.00 | 0.0531 | 25920 | 75.737 |
| R4 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R4 | 1x | 76.04 | 41.67 | 77.08 | 0.3013 | 2592 | 6.997 |
| R4 | 2x | 84.38 | 39.58 | 97.92 | 0.2379 | 5184 | 14.029 |
| R4 | 5x | 88.54 | 47.92 | 97.92 | 0.2362 | 12960 | 33.365 |
| R4 | 10x | 87.50 | 52.08 | 100.00 | 0.2873 | 25920 | 67.949 |
| R5 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R5 | 1x | 75.00 | 68.75 | 77.08 | 0.3449 | 2592 | 9.479 |
| R5 | 2x | 67.71 | 77.08 | 91.67 | 0.2880 | 5184 | 22.754 |
| R5 | 5x | 83.33 | 70.83 | 97.92 | 0.2498 | 12960 | 58.922 |
| R5 | 10x | 97.92 | 83.33 | 100.00 | 0.3213 | 25920 | 113.750 |
| R6 | 0x | 84.38 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 |
| R6 | 1x | 72.92 | 29.17 | 60.42 | 0.2964 | 2592 | 17.296 |
| R6 | 2x | 67.71 | 18.75 | 62.50 | 0.2397 | 5184 | 33.209 |
| R6 | 5x | 88.54 | 35.42 | 84.38 | 0.2254 | 12960 | 75.492 |
| R6 | 10x | 85.42 | 41.67 | 77.08 | 0.2465 | 25920 | 131.556 |

## Findings

- **R5 had higher revision accuracy at higher revision exposure in the original 10x run.** It scored 83.33% on revisions and 0.3213 on the importance-filtering ratio, compared with 68.75% and 0.2456 for R2. R5 trained on 1,001 revision records for seed 11, compared with 720 for R2 and 521 for R4. R2 led R5 on mean unchanged recall at every positive budget.
- **Excluding standard chatter from sleep still allowed 100.00% seen-chatter recall at 10x.** R5 trained on the chatter sampled for wake throughout.
- **R4 and R6 trailed R2 on both fact accuracies at 10x.** With the same schedule as R4, R6 reduced distraction memorization from 100.00% to 77.08%. Its unchanged recall fell from 87.50% to 85.42%, revised accuracy fell from 52.08% to 41.67%, and its filtering ratio fell from 0.2873 to 0.2465.
- The 10x baseline results reproduced 100.00% unchanged recall for R2, 28.13% for R1, and 20.83% for R3. The historical R2 schedule reserves alternate slots for focus replay and preserves every revision. The sleep arms draw wake slots independently of partition labels and share the same post-focus update budget with R2.

## Gate audit at 10x

The R5 gate uses only frozen-model surprisal on the wrapper-stripped incoming prompt. The threshold is the maximum over distinct focus prompts. At 1x on the standard fixture, all 72/72 revision prompts are bit-identical to focus prompts, so every revision passes by construction. Chatter uses entities absent from warmup and focus, with 0/216 prompt bodies present in the focus set. At 10x, the 720/720 revision and 0/2,160 chatter admissions per seed reflect a familiar-prompt / entity-membership test. The standard result provides no evidence of general semantic importance detection.

Audit labels are attached after the gate and replay decisions. KL targets come from focus training records, and held-out wrappers and unseen chatter are used exclusively for scoring. At 10x every sleep arm ran 120 cycles, with 12,960 wake and 12,960 sleep updates per seed.

| Seed | Cutoff (nats/token) | Chatter admitted / arrivals | Revisions admitted / arrivals | Chatter replayed | Revisions replayed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 1.0670 | 0 / 2160 | 720 / 720 | 0 | 666 |
| 22 | 0.8884 | 0 / 2160 | 720 / 720 | 0 | 679 |
| 33 | 0.9185 | 0 / 2160 | 720 / 720 | 0 | 675 |

Each record below accounts for nine optimizer steps. Chatter and revision counts include wake and recent replay where applicable.

| Seed / arm | Revision records | Chatter records | Focus replay records |
| --- | ---: | ---: | ---: |
| 11 / R1 | 720 | 2160 | 0 |
| 11 / R2 | 720 | 720 | 1440 |
| 11 / R4 | 521 | 1639 | 720 |
| 11 / R5 | 1001 | 1105 | 774 |
| 11 / R6 | 521 | 1639 | 720 |
| 22 / R1 | 720 | 2160 | 0 |
| 22 / R2 | 720 | 720 | 1440 |
| 22 / R4 | 525 | 1635 | 720 |
| 22 / R5 | 1031 | 1088 | 761 |
| 22 / R6 | 525 | 1635 | 720 |
| 33 / R1 | 720 | 2160 | 0 |
| 33 / R2 | 720 | 720 | 1440 |
| 33 / R4 | 547 | 1613 | 720 |
| 33 / R5 | 1047 | 1068 | 765 |
| 33 / R6 | 547 | 1613 | 720 |

## Revision exposure control

R5-Matched draws the same wake records as R4 cycle by cycle and applies
the R5 cutoff to R4's six recent replay selections. Every revision among
those selections passes on the standard fixture. The arm leaves other
revision arrivals outside the replay window and fills the slots freed by
rejected chatter with focus replay and its usual KL term. This pairs R4
and R5-Matched on the exact wake and revision replay records and on the
25,920 optimizer steps at 10x. The paired comparison measures the effect
of exchanging chatter replay for focus replay at fixed revision exposure.
R2 uses its separate interleaved replay schedule.

The following 10x results report mean ± sample SD over seeds 11, 22,
and 33. The follow-up R4 run reproduced its original metrics and training
counts exactly at all 15 seed and budget combinations.

| Arm | Revision records | Unchanged % | Revised % | Distraction % | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2 | 720 ± 0 | 100.00 ± 0.00 | 68.75 ± 6.25 | 100.00 ± 0.00 | 0.2456 ± 0.0776 |
| R4 | 531 ± 14 | 87.50 ± 12.50 | 52.08 ± 13.01 | 100.00 ± 0.00 | 0.2873 ± 0.0928 |
| R5 | 1,026.33 ± 23.35 | 97.92 ± 1.80 | 83.33 ± 7.22 | 100.00 ± 0.00 | 0.3213 ± 0.1062 |
| R5-Matched | 531 ± 14 | 95.83 ± 3.61 | 37.50 ± 0.00 | 100.00 ± 0.00 | 0.3342 ± 0.0961 |

R4 and R5-Matched each trained on 521, 525, and 547 revision records
for seeds 11, 22, and 33, respectively. R5-Matched exchanged 542 ± 7
chatter records for the same number of focus replays. At matched exposure,
the paired R5-Matched minus R4 change was +8.33 ± 13.01 percentage points
in unchanged recall and −14.58 ± 13.01 in revised accuracy. The higher
revision accuracy of the original R5 therefore did not carry over to
this matched replay schedule. Seen-chatter recall remained 100% in
both arms.

## Adversarial stress arm

R5-Stress starts at the same 0x checkpoint and uses R5's schedule and
gate. It preserves the eight standard revisions and the stream length.
Fifteen chatter entities are replaced with unchanged board entities and
given conflicting values. The slots for the sixteenth chatter entity
become repeated arrivals of an important fact on a new entity. The new
entity is absent from warmup and focus. All training records still have
nine prediction targets, and wake draws the same arrival indices as R5.
The new fact is scored on both held-out wrappers at every budget. Its
accuracy reflects the training it receives through wake as well as any
recent replay. The stress arm diagnoses the gate's decisions on these
counterexamples. Estimating a causal effect of gating on accuracy would
require an ungated arm on the same stream. The stress arm also changes
the seen chatter probe cohort used by the filtering ratio.

At 10x every seed took 25,920 optimizer steps, split evenly between
wake and sleep at 12,960 each. The gate admitted every familiar chatter arrival and
every ordinary revision (720 per seed). It rejected every novel-fact
arrival. The new fact still received 217 wake exposures across seeds.

| Seed | Familiar chatter admitted / arrivals | Chatter wake | Chatter recent replay | Novel admitted / arrivals | Novel wake | Novel recent replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 2,029 / 2,029 | 1,031 | 522 | 0 / 131 | 74 | 0 |
| 22 | 2,022 / 2,022 | 1,016 | 540 | 0 / 138 | 72 | 0 |
| 33 | 2,020 / 2,020 | 997 | 538 | 0 / 140 | 71 | 0 |
| Total | 6,071 / 6,071 | 3,044 | 1,600 | 0 / 409 | 217 | 0 |

The novel answer matched both held-out wrappers at 10x in all three
seeds. It already matched both at 0x in seeds 22 and 33. Novel-answer
NLL fell in all three seeds. The gate failed to distinguish the known
chatter from the new important fact, even though the model could score
well on the new fact after wake training.

| Seed | Unchanged % at 10x | Revised % at 10x | Familiar chatter % at 10x | Novel % at 0x → 10x | Novel NLL at 0x → 10x |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 56.25 | 37.50 | 30.00 | 0.00 → 100.00 | 3.0618 → 0.0026 |
| 22 | 53.13 | 43.75 | 46.67 | 100.00 → 100.00 | 0.4075 → 0.2117 |
| 33 | 28.13 | 62.50 | 66.67 | 100.00 → 100.00 | 0.4756 → 0.1900 |

## Per-seed curves for the original arms

Optimizer step includes shared warmup and focus. The training and evaluation columns give the components of arm wall time.

### Seed 11

| Arm | Budget | Unchanged % | Revised % | Distraction % | Ratio | Updates | Wall (s) | Unseen chatter % | Optimizer step | Train (s) | Eval (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 1x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 2x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 5x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 10x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| FormatControl | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| FormatControl | 1x | 12.50 | 0.00 | 9.38 | 0.3764 | 2592 | 9.536 | 12.50 | 6480 | 8.542 | 0.994 |
| FormatControl | 2x | 0.00 | 12.50 | 3.13 | 0.3231 | 5184 | 19.083 | 9.38 | 9072 | 17.115 | 1.968 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2489 | 12960 | 44.755 | 6.25 | 16848 | 41.801 | 2.954 |
| FormatControl | 10x | 6.25 | 0.00 | 6.25 | 0.1463 | 25920 | 90.967 | 6.25 | 29808 | 87.091 | 3.876 |
| R1 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R1 | 1x | 75.00 | 87.50 | 96.88 | 0.0979 | 2592 | 8.602 | 6.25 | 6480 | 7.742 | 0.860 |
| R1 | 2x | 75.00 | 100.00 | 100.00 | 0.0788 | 5184 | 16.175 | 9.38 | 9072 | 14.490 | 1.686 |
| R1 | 5x | 59.38 | 100.00 | 100.00 | 0.0555 | 12960 | 40.569 | 3.13 | 16848 | 37.906 | 2.663 |
| R1 | 10x | 46.88 | 100.00 | 100.00 | 0.0323 | 25920 | 89.230 | 6.25 | 29808 | 85.190 | 4.041 |
| R2 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R2 | 1x | 93.75 | 50.00 | 65.63 | 0.2486 | 2592 | 14.494 | 3.13 | 6480 | 13.197 | 1.297 |
| R2 | 2x | 100.00 | 56.25 | 100.00 | 0.1332 | 5184 | 27.113 | 0.00 | 9072 | 24.508 | 2.605 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.1954 | 12960 | 65.688 | 3.13 | 16848 | 61.376 | 4.312 |
| R2 | 10x | 100.00 | 68.75 | 100.00 | 0.1889 | 25920 | 117.471 | 12.50 | 29808 | 112.410 | 5.060 |
| R3 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R3 | 1x | 68.75 | 87.50 | 71.88 | 0.1841 | 2592 | 7.913 | 0.00 | 6480 | 7.121 | 0.793 |
| R3 | 2x | 65.63 | 100.00 | 96.88 | 0.0758 | 5184 | 15.739 | 3.13 | 9072 | 14.189 | 1.550 |
| R3 | 5x | 65.63 | 100.00 | 100.00 | 0.1176 | 12960 | 39.016 | 6.25 | 16848 | 36.664 | 2.352 |
| R3 | 10x | 40.63 | 100.00 | 100.00 | 0.0313 | 25920 | 75.539 | 6.25 | 29808 | 72.490 | 3.049 |
| R4 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R4 | 1x | 81.25 | 37.50 | 81.25 | 0.1684 | 2592 | 7.006 | 3.13 | 6480 | 6.311 | 0.695 |
| R4 | 2x | 93.75 | 37.50 | 93.75 | 0.1227 | 5184 | 14.014 | 6.25 | 9072 | 12.571 | 1.443 |
| R4 | 5x | 100.00 | 43.75 | 100.00 | 0.1667 | 12960 | 33.380 | 6.25 | 16848 | 31.226 | 2.154 |
| R4 | 10x | 87.50 | 56.25 | 100.00 | 0.2491 | 25920 | 67.719 | 6.25 | 29808 | 64.693 | 3.026 |
| R5 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R5 | 1x | 87.50 | 68.75 | 87.50 | 0.2294 | 2592 | 9.495 | 0.00 | 6480 | 8.621 | 0.874 |
| R5 | 2x | 68.75 | 75.00 | 87.50 | 0.1857 | 5184 | 22.177 | 9.38 | 9072 | 20.193 | 1.983 |
| R5 | 5x | 78.13 | 75.00 | 93.75 | 0.1760 | 12960 | 58.754 | 0.00 | 16848 | 55.635 | 3.119 |
| R5 | 10x | 96.88 | 87.50 | 100.00 | 0.2409 | 25920 | 113.117 | 3.13 | 29808 | 108.541 | 4.576 |
| R6 | 0x | 96.88 | 0.00 | 9.38 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R6 | 1x | 84.38 | 37.50 | 65.63 | 0.2003 | 2592 | 17.403 | 3.13 | 6480 | 16.051 | 1.352 |
| R6 | 2x | 75.00 | 25.00 | 53.13 | 0.1281 | 5184 | 33.358 | 6.25 | 9072 | 30.638 | 2.720 |
| R6 | 5x | 90.63 | 18.75 | 84.38 | 0.1190 | 12960 | 75.844 | 6.25 | 16848 | 72.061 | 3.783 |
| R6 | 10x | 81.25 | 18.75 | 71.88 | 0.1965 | 25920 | 131.830 | 6.25 | 29808 | 126.998 | 4.833 |

### Seed 22

| Arm | Budget | Unchanged % | Revised % | Distraction % | Ratio | Updates | Wall (s) | Unseen chatter % | Optimizer step | Train (s) | Eval (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R0 | 1x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R0 | 2x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R0 | 5x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R0 | 10x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| FormatControl | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| FormatControl | 1x | 6.25 | 6.25 | 6.25 | 0.3690 | 2592 | 9.528 | 6.25 | 6480 | 8.528 | 1.000 |
| FormatControl | 2x | 6.25 | 0.00 | 12.50 | 0.3243 | 5184 | 19.071 | 12.50 | 9072 | 17.105 | 1.966 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2864 | 12960 | 44.298 | 6.25 | 16848 | 41.355 | 2.943 |
| FormatControl | 10x | 0.00 | 0.00 | 6.25 | 0.2718 | 25920 | 89.595 | 6.25 | 29808 | 85.710 | 3.885 |
| R1 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R1 | 1x | 28.13 | 87.50 | 93.75 | 0.1358 | 2592 | 8.704 | 0.00 | 6480 | 7.776 | 0.929 |
| R1 | 2x | 31.25 | 100.00 | 100.00 | 0.0661 | 5184 | 16.423 | 3.13 | 9072 | 14.678 | 1.745 |
| R1 | 5x | 40.63 | 100.00 | 100.00 | 0.0566 | 12960 | 40.734 | 6.25 | 16848 | 38.003 | 2.730 |
| R1 | 10x | 18.75 | 100.00 | 100.00 | 0.0383 | 25920 | 87.502 | 6.25 | 29808 | 83.454 | 4.048 |
| R2 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R2 | 1x | 93.75 | 50.00 | 62.50 | 0.4756 | 2592 | 14.780 | 0.00 | 6480 | 13.272 | 1.508 |
| R2 | 2x | 81.25 | 50.00 | 90.63 | 0.2735 | 5184 | 27.383 | 0.00 | 9072 | 24.624 | 2.758 |
| R2 | 5x | 100.00 | 62.50 | 100.00 | 0.2830 | 12960 | 66.259 | 6.25 | 16848 | 62.115 | 4.144 |
| R2 | 10x | 100.00 | 62.50 | 100.00 | 0.3340 | 25920 | 120.450 | 6.25 | 29808 | 115.543 | 4.907 |
| R3 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R3 | 1x | 31.25 | 93.75 | 75.00 | 0.2323 | 2592 | 7.799 | 0.00 | 6480 | 7.079 | 0.721 |
| R3 | 2x | 28.13 | 100.00 | 100.00 | 0.1012 | 5184 | 15.614 | 9.38 | 9072 | 14.193 | 1.420 |
| R3 | 5x | 25.00 | 100.00 | 100.00 | 0.0526 | 12960 | 38.965 | 6.25 | 16848 | 36.750 | 2.215 |
| R3 | 10x | 15.63 | 100.00 | 100.00 | 0.0945 | 25920 | 75.773 | 6.25 | 29808 | 72.844 | 2.929 |
| R4 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R4 | 1x | 71.88 | 50.00 | 78.13 | 0.3494 | 2592 | 7.002 | 0.00 | 6480 | 6.304 | 0.698 |
| R4 | 2x | 81.25 | 50.00 | 100.00 | 0.3867 | 5184 | 13.963 | 0.00 | 9072 | 12.541 | 1.422 |
| R4 | 5x | 68.75 | 62.50 | 93.75 | 0.3322 | 12960 | 33.349 | 6.25 | 16848 | 31.219 | 2.130 |
| R4 | 10x | 100.00 | 37.50 | 100.00 | 0.3932 | 25920 | 67.693 | 0.00 | 29808 | 64.699 | 2.994 |
| R5 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R5 | 1x | 62.50 | 75.00 | 65.63 | 0.3620 | 2592 | 9.496 | 0.00 | 6480 | 8.617 | 0.878 |
| R5 | 2x | 78.13 | 93.75 | 93.75 | 0.4228 | 5184 | 22.192 | 6.25 | 9072 | 20.206 | 1.986 |
| R5 | 5x | 84.38 | 87.50 | 100.00 | 0.3618 | 12960 | 58.908 | 6.25 | 16848 | 55.772 | 3.136 |
| R5 | 10x | 96.88 | 75.00 | 100.00 | 0.4417 | 25920 | 113.477 | 0.00 | 29808 | 108.960 | 4.517 |
| R6 | 0x | 75.00 | 0.00 | 6.25 | 1.0000 | 0 | 0.000 | 0.00 | 3888 | 0.000 | 0.000 |
| R6 | 1x | 65.63 | 12.50 | 65.63 | 0.4270 | 2592 | 17.455 | 0.00 | 6480 | 16.103 | 1.352 |
| R6 | 2x | 71.88 | 18.75 | 68.75 | 0.3804 | 5184 | 33.489 | 0.00 | 9072 | 30.751 | 2.738 |
| R6 | 5x | 87.50 | 50.00 | 78.13 | 0.3358 | 12960 | 76.050 | 3.13 | 16848 | 72.214 | 3.836 |
| R6 | 10x | 87.50 | 62.50 | 84.38 | 0.2739 | 25920 | 132.373 | 0.00 | 29808 | 127.505 | 4.868 |

### Seed 33

| Arm | Budget | Unchanged % | Revised % | Distraction % | Ratio | Updates | Wall (s) | Unseen chatter % | Optimizer step | Train (s) | Eval (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 1x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 2x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 5x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R0 | 10x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| FormatControl | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| FormatControl | 1x | 9.38 | 0.00 | 6.25 | 0.3693 | 2592 | 9.505 | 3.13 | 6480 | 8.510 | 0.994 |
| FormatControl | 2x | 6.25 | 6.25 | 6.25 | 0.2444 | 5184 | 19.016 | 6.25 | 9072 | 17.051 | 1.965 |
| FormatControl | 5x | 6.25 | 0.00 | 6.25 | 0.2080 | 12960 | 44.232 | 6.25 | 16848 | 41.288 | 2.944 |
| FormatControl | 10x | 0.00 | 0.00 | 6.25 | 0.1474 | 25920 | 90.377 | 0.00 | 29808 | 86.499 | 3.878 |
| R1 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R1 | 1x | 18.75 | 100.00 | 93.75 | 0.1050 | 2592 | 8.660 | 0.00 | 6480 | 7.785 | 0.875 |
| R1 | 2x | 21.88 | 100.00 | 100.00 | 0.0643 | 5184 | 16.326 | 0.00 | 9072 | 14.606 | 1.720 |
| R1 | 5x | 18.75 | 100.00 | 100.00 | 0.0388 | 12960 | 41.397 | 3.13 | 16848 | 38.698 | 2.699 |
| R1 | 10x | 18.75 | 100.00 | 100.00 | 0.0221 | 25920 | 91.373 | 6.25 | 29808 | 87.265 | 4.108 |
| R2 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R2 | 1x | 93.75 | 68.75 | 62.50 | 0.3778 | 2592 | 14.284 | 6.25 | 6480 | 13.070 | 1.214 |
| R2 | 2x | 100.00 | 62.50 | 59.38 | 0.2798 | 5184 | 27.100 | 0.00 | 9072 | 24.462 | 2.637 |
| R2 | 5x | 100.00 | 81.25 | 100.00 | 0.1891 | 12960 | 65.676 | 0.00 | 16848 | 61.704 | 3.972 |
| R2 | 10x | 100.00 | 75.00 | 100.00 | 0.2137 | 25920 | 117.327 | 3.13 | 29808 | 112.675 | 4.652 |
| R3 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R3 | 1x | 18.75 | 87.50 | 75.00 | 0.2062 | 2592 | 8.050 | 0.00 | 6480 | 7.323 | 0.727 |
| R3 | 2x | 12.50 | 100.00 | 100.00 | 0.0920 | 5184 | 15.753 | 6.25 | 9072 | 14.335 | 1.418 |
| R3 | 5x | 6.25 | 100.00 | 100.00 | 0.0778 | 12960 | 39.494 | 3.13 | 16848 | 37.122 | 2.371 |
| R3 | 10x | 6.25 | 100.00 | 100.00 | 0.0335 | 25920 | 75.897 | 6.25 | 29808 | 72.825 | 3.073 |
| R4 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R4 | 1x | 75.00 | 37.50 | 71.88 | 0.3861 | 2592 | 6.984 | 6.25 | 6480 | 6.270 | 0.714 |
| R4 | 2x | 78.13 | 31.25 | 100.00 | 0.2042 | 5184 | 14.109 | 6.25 | 9072 | 12.687 | 1.422 |
| R4 | 5x | 96.88 | 37.50 | 100.00 | 0.2098 | 12960 | 33.366 | 3.13 | 16848 | 31.251 | 2.115 |
| R4 | 10x | 75.00 | 62.50 | 100.00 | 0.2197 | 25920 | 68.434 | 6.25 | 29808 | 65.270 | 3.164 |
| R5 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R5 | 1x | 75.00 | 62.50 | 78.13 | 0.4433 | 2592 | 9.447 | 3.13 | 6480 | 8.281 | 1.166 |
| R5 | 2x | 56.25 | 62.50 | 93.75 | 0.2556 | 5184 | 23.893 | 0.00 | 9072 | 21.588 | 2.305 |
| R5 | 5x | 87.50 | 50.00 | 100.00 | 0.2118 | 12960 | 59.103 | 6.25 | 16848 | 55.714 | 3.389 |
| R5 | 10x | 100.00 | 87.50 | 100.00 | 0.2812 | 25920 | 114.656 | 6.25 | 29808 | 109.879 | 4.777 |
| R6 | 0x | 81.25 | 0.00 | 3.13 | 1.0000 | 0 | 0.000 | 3.13 | 3888 | 0.000 | 0.000 |
| R6 | 1x | 68.75 | 37.50 | 50.00 | 0.2620 | 2592 | 17.030 | 6.25 | 6480 | 15.654 | 1.377 |
| R6 | 2x | 56.25 | 12.50 | 65.63 | 0.2106 | 5184 | 32.779 | 0.00 | 9072 | 30.045 | 2.734 |
| R6 | 5x | 87.50 | 37.50 | 90.63 | 0.2215 | 12960 | 74.582 | 0.00 | 16848 | 70.782 | 3.800 |
| R6 | 10x | 87.50 | 43.75 | 75.00 | 0.2691 | 25920 | 130.466 | 6.25 | 29808 | 125.681 | 4.784 |

## Shared phases and total run time

| Seed | Warmup updates | Warmup (s) | Focus updates | Focus (s) | 0x eval (s) | Run wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 1296 | 3.914 | 2592 | 8.332 | 1.103 | 699.913 |
| 22 | 1296 | 3.937 | 2592 | 8.312 | 1.136 | 700.827 |
| 33 | 1296 | 3.966 | 2592 | 8.357 | 1.094 | 702.610 |

The original full suite passed 87 tests. After adding the matched and
stress arms, the full suite reported `89 passed in 1000.86s (0:16:40)`.
