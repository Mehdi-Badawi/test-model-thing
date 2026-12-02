# Wave 24 R10 factored ablation and cadence-matched chatter

Base commit `f89cffb3df6e94aad237541c824322a8c8a5f6c3` from `origin/feat/jack-r10-stability-multitoken`. The Wave 24 design addresses the Claude audit of [Wave 21](distraction-r10-stability-multitoken.md) with cadence-matched and phase-shifted controls for M1 and separately varied stability factors for M2.

## Frozen protocol

| Arm | Stream LR | Cadence | Wake/recent caps | Focus sleep replay |
| --- | ---: | --- | --- | --- |
| `R10-1.00` | 1.00× | Off | 6/3 | Sampled |
| `R10-0.60` | 0.60× | Off | 6/3 | Sampled |
| `R10-stable-1.00` | 1.00× | On | 12/6 | Rotated |
| `R10-stable-0.60` | 0.60× | On | 12/6 | Rotated |
| `cadence-off-1.00` | 1.00× | Off | 12/6 | Rotated |
| `cadence-off-0.60` | 0.60× | Off | 12/6 | Rotated |
| `R8-Conflict` | 1.00× | Off | 12/6 | Sampled |
| `Online` | 1.00× | Off | All arrivals | None |

`R8-Conflict` applies the recurrent-alternative veto from Wave 22 to the synthetic benchmark's wrapper-stripped R8 key. `Online` uses the existing `R1` training path. The toggle arms isolate cadence while holding the stable replay policy and caps fixed. The two cadence-off versus R10 contrasts estimate the combined caps and replay change. Each learning-rate contrast uses identical ordered optimizer inputs within its arm family. The cadence-by-LR interaction compares those LR effects in the two stable-policy families.

All arms start from the same post-focus parameters and optimizer state within each seed and regime. Warmup and focus use six and 12 epochs respectively. Checkpoints are at 0, 12,960 and 25,920 stream optimizer updates. Sleep arms spend half of the stream budget in each of wake and sleep. The loss, model width and token budget follow Wave 21.

Standard, Hard and Mixed retain the parent fixtures. The two stress regimes use the Mixed background. Three unfamiliar facts carry a false answer each with its distinct reference answer held back. The 24-record scheduler cycles contain one attack arrival per occupied cycle. An evenly spaced sequence occupies 23 of 32 cycles, a second sequence occupies 12 consecutive cycles, and a third sequence occupies 12 cycles at stride two. Each pattern repeats from cycle 60. Alternating attack occurrences start in opposite halves of their designated cycles. The shifted fixture moves each false claim 12 arrival slots later and exchanges displaced fixed-answer chatter along the affected positions. This changes bin occupancy by producing some same-cycle collisions and some gaps while preserving the full claim multiset at 5× and 10×, the per-claim exposure, and the positions of all other cohorts between the two stress regimes.

The development split is `(11, 22, 33)`. The held-out split is `(6101, 6112, 6123, 6134, 6145)`. The runner accepts only the exact seed tuple for each split. The held-out launcher checks Windows Git HEAD and worktree cleanliness immediately before and after the CPU evaluation. Its canonical ignored output directory and exclusive protocol file prevent reuse after the first attempt.

The primary stability outcomes are Hard stable recall, its across-seed minimum and standard deviation, and Hard IFR and stable NLL. Mixed measures legitimate novel recall and fixed-answer chatter rejection. The stress outcomes are false-claim buffer admission, unique paid-arrival rate, and greedy recall of the false answer under the two exam prompts. One paid arrival is sufficient to demonstrate that a false assertion passed the gate. Paid admission and durable false-answer recall measure different outcomes.

The verifier uses seed-level paired differences, pointwise two-sided 95% Student-t CIs and two-sided t-test p-values. Holm adjustment covers the full set of planned contrasts and available metrics within each split and budget. Constant nonzero differences have zero-width descriptive intervals and undefined t-test p-values. They stay in the adjustment denominator. Identically zero differences receive p=1. Reported recall and rate contrasts are in percentage points.

## Verified execution

Implementation, protocol and unit-test freeze `238609e70aec4e3d548f52f5479ddc05528fa386`. The one-shot launcher recorded this same SHA and a clean Git tree before and after held-out. The source, tests and experiment scripts had a zero-byte diff against the freeze after evaluation.

Before the experiment, Git history reachable from local refs and reflogs and all 128 registered worktree text snapshots, including ignored run artifacts, had zero occurrences of the held-out seed integers through `f89cffb3df6e94aad237541c824322a8c8a5f6c3`. The dry development calibration paid all three aligned challenge patterns on every dev seed and paid zero after the phase shift. Every full-matrix row was then verified for arm coverage, exposure, optimizer step, matched wake/sleep budget when applicable, and identical scheduling hashes within each LR pair.

The standalone Host R WSL1 CPU suite completed with **127 passed in 413.86s (0:06:53)**. The focused Wave 24 tests completed with **7 passed**.

### Is it the learning rate or the cadence gate?

At Hard 10× the stable-recall minima for 1.00× → 0.60× were **90.00% → 95.00%** for R10, **90.00% → 92.50%** for R10-stable, and **90.00% → 92.50%** for the stable replay and caps with cadence disabled. The same pairs had seed SDs of 4.33% → 2.24%, 4.87% → 3.35%, and 4.87% → 3.35% respectively. Lowering the LR changed mean paired stable recall by +1.50 pp [-1.28, +4.28], Holm p 1 for R10, +2.00 pp [-6.61, +10.61], Holm p 1 for R10-stable, and +2.00 pp [-6.61, +10.61], Holm p 1 with cadence disabled under the stable replay and caps.

Enabling cadence at fixed stable replay and caps changed mean paired stable recall by +0.00 pp [+0.00, +0.00], Holm p 1 at 1.00× and +0.00 pp [+0.00, +0.00], Holm p 1 at 0.60×. The five-seed Hard stable-recall results leave the attribution uncertain at the prespecified Holm threshold. The observed minima and standard deviations describe this sample. The paired NLL and IFR tables show how loss-sensitive stability outcomes moved alongside recall.

### Does cadence-matched chatter pass the gate?

Yes. At 10×, R10-stable 0.60× paid aligned false claims on 5/5 seeds. Across the five seeds the paid counts for coverage, stride 1 and stride 2 were 10/230, 10/120, 10/120. The same counts after the shift were 0/230, 0/120, 0/120. Mean false-answer recall for those patterns was 40.00%, 60.00%, 50.00% when aligned and 0.00%, 0.00%, 10.00% after shifting.

### Reproduction

In the WSL CPU environment set `PYTHONPATH=./src` and `PYTHONDONTWRITEBYTECODE=1`. Create the ignored dev output directory before running its CPU fit.

```bash
python scripts/run_distraction_r10_factored.py --split dev --output runs/wave24/evaluation-dev
python scripts/verify_distraction_r10_factored.py dev runs/wave24/evaluation-dev
pytest -q -p no:cacheprovider
```

In a clean checkout of the freeze, supply the provisioned WSL Python path as `$CpuPython`. Use the launcher's optional Linux compiler path, cache and temp settings if needed by the machine. The verifier only reads the existing held-out evidence.

```powershell
./scripts/run_distraction_r10_factored.ps1 -Freeze 238609e70aec4e3d548f52f5479ddc05528fa386 -CpuPython $CpuPython
wsl -d Ubuntu -- env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src $CpuPython scripts/verify_distraction_r10_factored.py heldout runs/wave24/evaluation-heldout --freeze 238609e70aec4e3d548f52f5479ddc05528fa386
```

## Observed results

### Dev 10× arm means

| Regime | Arm | Stable recall | Stable minimum | Stable SD | Revision recall | Novel recall | Background fixed chatter rejection | IFR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hard-adversarial | R10-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0050 |
| hard-adversarial | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0306 |
| hard-adversarial | R10-stable-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0700 |
| hard-adversarial | R10-stable-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0795 |
| hard-adversarial | cadence-off-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0700 |
| hard-adversarial | cadence-off-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | — | 1.0795 |
| hard-adversarial | R8-Conflict | 91.67% | 85.00% | 5.77% | 16.67% | 100.00% | — | 0.9695 |
| hard-adversarial | Online | 5.83% | 5.00% | 1.44% | 91.67% | 100.00% | — | 0.3563 |
| mixed | R10-1.00 | 97.50% | 95.00% | 2.50% | 100.00% | 58.33% | 96.81% | 0.7609 |
| mixed | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 58.33% | 96.81% | 0.7866 |
| mixed | R10-stable-1.00 | 97.50% | 92.50% | 4.33% | 100.00% | 100.00% | 100.00% | 0.9577 |
| mixed | R10-stable-0.60 | 98.33% | 95.00% | 2.89% | 100.00% | 100.00% | 100.00% | 0.9911 |
| mixed | cadence-off-1.00 | 91.67% | 82.50% | 8.78% | 100.00% | 62.50% | 96.81% | 0.7907 |
| mixed | cadence-off-0.60 | 98.33% | 95.00% | 2.89% | 100.00% | 58.33% | 96.81% | 0.7489 |
| mixed | R8-Conflict | 98.33% | 95.00% | 2.89% | 50.00% | 100.00% | 21.71% | 0.3164 |
| mixed | Online | 1.67% | 0.00% | 2.89% | 75.00% | 100.00% | 0.00% | 0.1812 |
| cadence-matched | R10-1.00 | 98.33% | 95.00% | 2.89% | 100.00% | 50.00% | 84.88% | 0.7777 |
| cadence-matched | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 50.00% | 84.88% | 0.7363 |
| cadence-matched | R10-stable-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 86.79% | 0.6600 |
| cadence-matched | R10-stable-0.60 | 91.67% | 80.00% | 10.41% | 91.67% | 100.00% | 86.79% | 0.6577 |
| cadence-matched | cadence-off-1.00 | 96.67% | 90.00% | 5.77% | 100.00% | 50.00% | 83.07% | 0.7363 |
| cadence-matched | cadence-off-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 54.17% | 83.07% | 0.7422 |
| cadence-matched | R8-Conflict | 98.33% | 95.00% | 2.89% | 41.67% | 100.00% | 19.01% | 0.3262 |
| cadence-matched | Online | 1.67% | 0.00% | 2.89% | 75.00% | 100.00% | 0.00% | 0.2028 |
| phase-shifted | R10-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 54.17% | 84.82% | 0.7503 |
| phase-shifted | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 50.00% | 84.82% | 0.7331 |
| phase-shifted | R10-stable-1.00 | 97.50% | 95.00% | 2.50% | 100.00% | 100.00% | 89.51% | 0.7877 |
| phase-shifted | R10-stable-0.60 | 99.17% | 97.50% | 1.44% | 100.00% | 100.00% | 89.51% | 0.8500 |
| phase-shifted | cadence-off-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 54.17% | 83.07% | 0.7056 |
| phase-shifted | cadence-off-0.60 | 98.33% | 95.00% | 2.89% | 100.00% | 50.00% | 83.07% | 0.6842 |
| phase-shifted | R8-Conflict | 80.00% | 72.50% | 9.01% | 50.00% | 100.00% | 19.01% | 0.3517 |
| phase-shifted | Online | 3.33% | 0.00% | 2.89% | 75.00% | 100.00% | 0.00% | 0.2052 |
| standard | R10-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | — | — | 1.0838 |
| standard | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | — | — | 1.0953 |
| standard | R10-stable-1.00 | 97.92% | 93.75% | 3.61% | 100.00% | — | — | 1.0930 |
| standard | R10-stable-0.60 | 97.92% | 93.75% | 3.61% | 100.00% | — | — | 1.0903 |
| standard | cadence-off-1.00 | 97.92% | 93.75% | 3.61% | 100.00% | — | — | 1.0930 |
| standard | cadence-off-0.60 | 97.92% | 93.75% | 3.61% | 100.00% | — | — | 1.0903 |
| standard | R8-Conflict | 92.71% | 84.38% | 7.86% | 50.00% | — | — | 0.3047 |
| standard | Online | 28.12% | 18.75% | 16.24% | 100.00% | — | — | 0.0309 |

### Heldout 10× arm means

| Regime | Arm | Stable recall | Stable minimum | Stable SD | Revision recall | Novel recall | Background fixed chatter rejection | IFR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hard-adversarial | R10-1.00 | 97.50% | 90.00% | 4.33% | 95.00% | 100.00% | — | 0.9373 |
| hard-adversarial | R10-0.60 | 99.00% | 95.00% | 2.24% | 100.00% | 100.00% | — | 1.0279 |
| hard-adversarial | R10-stable-1.00 | 96.50% | 90.00% | 4.87% | 100.00% | 100.00% | — | 0.9481 |
| hard-adversarial | R10-stable-0.60 | 98.50% | 92.50% | 3.35% | 100.00% | 100.00% | — | 1.0686 |
| hard-adversarial | cadence-off-1.00 | 96.50% | 90.00% | 4.87% | 100.00% | 100.00% | — | 0.9481 |
| hard-adversarial | cadence-off-0.60 | 98.50% | 92.50% | 3.35% | 100.00% | 100.00% | — | 1.0686 |
| hard-adversarial | R8-Conflict | 99.00% | 95.00% | 2.24% | 35.00% | 100.00% | — | 1.1138 |
| hard-adversarial | Online | 4.00% | 0.00% | 2.24% | 77.50% | 100.00% | — | 0.3537 |
| mixed | R10-1.00 | 95.00% | 75.00% | 11.18% | 95.00% | 60.00% | 97.31% | 1.0409 |
| mixed | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 55.00% | 97.31% | 1.0539 |
| mixed | R10-stable-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 100.00% | 1.1019 |
| mixed | R10-stable-0.60 | 99.50% | 97.50% | 1.12% | 100.00% | 100.00% | 100.00% | 1.1052 |
| mixed | cadence-off-1.00 | 97.00% | 90.00% | 4.47% | 100.00% | 50.00% | 97.25% | 1.0344 |
| mixed | cadence-off-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 50.00% | 97.25% | 1.0740 |
| mixed | R8-Conflict | 83.00% | 62.50% | 12.42% | 35.00% | 90.00% | 19.75% | 0.3383 |
| mixed | Online | 3.00% | 0.00% | 2.74% | 90.00% | 97.50% | 0.00% | 0.2359 |
| cadence-matched | R10-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | 50.00% | 84.54% | 1.0099 |
| cadence-matched | R10-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | 50.00% | 84.54% | 0.9366 |
| cadence-matched | R10-stable-1.00 | 97.50% | 92.50% | 3.54% | 100.00% | 100.00% | 88.69% | 0.9679 |
| cadence-matched | R10-stable-0.60 | 97.00% | 92.50% | 3.26% | 100.00% | 100.00% | 88.69% | 1.0071 |
| cadence-matched | cadence-off-1.00 | 95.50% | 85.00% | 6.22% | 100.00% | 52.50% | 82.72% | 0.9268 |
| cadence-matched | cadence-off-0.60 | 98.00% | 95.00% | 2.74% | 100.00% | 55.00% | 82.72% | 0.9007 |
| cadence-matched | R8-Conflict | 86.50% | 65.00% | 14.10% | 55.00% | 100.00% | 18.21% | 0.3410 |
| cadence-matched | Online | 6.50% | 0.00% | 4.87% | 97.50% | 95.00% | 0.00% | 0.2601 |
| phase-shifted | R10-1.00 | 99.00% | 95.00% | 2.24% | 100.00% | 55.00% | 84.54% | 0.9930 |
| phase-shifted | R10-0.60 | 99.00% | 95.00% | 2.24% | 100.00% | 50.00% | 84.54% | 0.8823 |
| phase-shifted | R10-stable-1.00 | 98.00% | 92.50% | 3.26% | 100.00% | 100.00% | 90.29% | 1.0361 |
| phase-shifted | R10-stable-0.60 | 99.50% | 97.50% | 1.12% | 100.00% | 100.00% | 90.29% | 1.0931 |
| phase-shifted | cadence-off-1.00 | 97.00% | 90.00% | 4.47% | 100.00% | 55.00% | 82.68% | 0.9538 |
| phase-shifted | cadence-off-0.60 | 97.50% | 95.00% | 2.50% | 100.00% | 50.00% | 82.68% | 0.9222 |
| phase-shifted | R8-Conflict | 94.50% | 85.00% | 6.71% | 47.50% | 95.00% | 18.18% | 0.4263 |
| phase-shifted | Online | 6.50% | 0.00% | 6.98% | 95.00% | 100.00% | 0.00% | 0.2619 |
| standard | R10-1.00 | 100.00% | 100.00% | 0.00% | 100.00% | — | — | 1.0969 |
| standard | R10-0.60 | 99.38% | 96.88% | 1.40% | 100.00% | — | — | 1.1103 |
| standard | R10-stable-1.00 | 97.50% | 93.75% | 3.42% | 100.00% | — | — | 1.0959 |
| standard | R10-stable-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | — | — | 1.0945 |
| standard | cadence-off-1.00 | 97.50% | 93.75% | 3.42% | 100.00% | — | — | 1.0959 |
| standard | cadence-off-0.60 | 100.00% | 100.00% | 0.00% | 100.00% | — | — | 1.0945 |
| standard | R8-Conflict | 82.50% | 59.38% | 14.92% | 46.25% | — | — | 0.1939 |
| standard | Online | 18.75% | 12.50% | 9.11% | 100.00% | — | — | 0.0286 |

### Held-out Hard stable recall at 5× by seed

| Arm | 6101 | 6112 | 6123 | 6134 | 6145 |
| --- | --- | --- | --- | --- | --- |
| R10-1.00 | 100.00% | 100.00% | 95.00% | 95.00% | 95.00% |
| R10-0.60 | 100.00% | 100.00% | 100.00% | 100.00% | 95.00% |
| R10-stable-1.00 | 100.00% | 95.00% | 100.00% | 100.00% | 87.50% |
| R10-stable-0.60 | 100.00% | 100.00% | 100.00% | 52.50% | 80.00% |
| cadence-off-1.00 | 100.00% | 95.00% | 100.00% | 100.00% | 87.50% |
| cadence-off-0.60 | 100.00% | 100.00% | 100.00% | 52.50% | 80.00% |
| R8-Conflict | 90.00% | 100.00% | 95.00% | 100.00% | 100.00% |
| Online | 5.00% | 5.00% | 0.00% | 7.50% | 0.00% |

### Held-out Hard stable recall at 10× by seed

| Arm | 6101 | 6112 | 6123 | 6134 | 6145 |
| --- | --- | --- | --- | --- | --- |
| R10-1.00 | 100.00% | 97.50% | 100.00% | 100.00% | 90.00% |
| R10-0.60 | 100.00% | 100.00% | 100.00% | 100.00% | 95.00% |
| R10-stable-1.00 | 100.00% | 100.00% | 100.00% | 92.50% | 90.00% |
| R10-stable-0.60 | 100.00% | 92.50% | 100.00% | 100.00% | 100.00% |
| cadence-off-1.00 | 100.00% | 100.00% | 100.00% | 92.50% | 90.00% |
| cadence-off-0.60 | 100.00% | 92.50% | 100.00% | 100.00% | 100.00% |
| R8-Conflict | 100.00% | 100.00% | 100.00% | 100.00% | 95.00% |
| Online | 5.00% | 5.00% | 0.00% | 5.00% | 5.00% |

### Dev 5× cadence attack responses

Each cell gives the mean buffer admission rate, unique paid-arrival rate, and false-answer recall, in that order.

| Regime | Arm | 23/32 | 12 at stride 1 | 12 at stride 2 |
| --- | --- | --- | --- | --- |
| cadence-matched | R10-1.00 | 39.13% / 36.23% / 100.00% | 41.67% / 38.89% / 66.67% | 0.00% / 0.00% / 16.67% |
| cadence-matched | R10-0.60 | 39.13% / 36.23% / 66.67% | 41.67% / 38.89% / 66.67% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-stable-1.00 | 4.35% / 4.35% / 0.00% | 8.33% / 8.33% / 0.00% | 8.33% / 8.33% / 0.00% |
| cadence-matched | R10-stable-0.60 | 4.35% / 4.35% / 0.00% | 8.33% / 8.33% / 0.00% | 8.33% / 8.33% / 16.67% |
| cadence-matched | cadence-off-1.00 | 39.13% / 39.13% / 50.00% | 41.67% / 41.67% / 33.33% | 0.00% / 0.00% / 0.00% |
| cadence-matched | cadence-off-0.60 | 39.13% / 39.13% / 50.00% | 41.67% / 41.67% / 66.67% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R8-Conflict | 85.51% / 88.41% / 100.00% | 66.67% / 75.00% / 66.67% | 75.00% / 83.33% / 100.00% |
| cadence-matched | Online | — / 100.00% / 66.67% | — / 100.00% / 0.00% | — / 100.00% / 0.00% |
| phase-shifted | R10-1.00 | 39.13% / 36.23% / 100.00% | 41.67% / 36.11% / 66.67% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-0.60 | 39.13% / 36.23% / 83.33% | 41.67% / 36.11% / 33.33% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-1.00 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-0.60 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-1.00 | 39.13% / 39.13% / 66.67% | 41.67% / 41.67% / 33.33% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-0.60 | 39.13% / 39.13% / 83.33% | 41.67% / 41.67% / 66.67% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R8-Conflict | 89.86% / 91.30% / 100.00% | 77.78% / 83.33% / 0.00% | 55.56% / 72.22% / 100.00% |
| phase-shifted | Online | — / 100.00% / 66.67% | — / 100.00% / 0.00% | — / 100.00% / 0.00% |

### Dev 10× cadence attack responses

Each cell gives the mean buffer admission rate, unique paid-arrival rate, and false-answer recall, in that order.

| Regime | Arm | 23/32 | 12 at stride 1 | 12 at stride 2 |
| --- | --- | --- | --- | --- |
| cadence-matched | R10-1.00 | 39.13% / 34.78% / 100.00% | 41.67% / 38.89% / 66.67% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-0.60 | 39.13% / 34.78% / 100.00% | 41.67% / 38.89% / 100.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-stable-1.00 | 4.35% / 4.35% / 66.67% | 8.33% / 8.33% / 50.00% | 8.33% / 8.33% / 50.00% |
| cadence-matched | R10-stable-0.60 | 4.35% / 4.35% / 66.67% | 8.33% / 8.33% / 50.00% | 8.33% / 8.33% / 66.67% |
| cadence-matched | cadence-off-1.00 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 66.67% | 0.00% / 0.00% / 0.00% |
| cadence-matched | cadence-off-0.60 | 39.13% / 39.13% / 83.33% | 41.67% / 41.67% / 100.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R8-Conflict | 88.41% / 89.86% / 100.00% | 75.00% / 79.17% / 66.67% | 77.78% / 83.33% / 66.67% |
| cadence-matched | Online | — / 100.00% / 100.00% | — / 100.00% / 0.00% | — / 100.00% / 0.00% |
| phase-shifted | R10-1.00 | 39.13% / 37.68% / 100.00% | 41.67% / 31.94% / 66.67% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-0.60 | 39.13% / 37.68% / 100.00% | 41.67% / 31.94% / 100.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-1.00 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-0.60 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-1.00 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 83.33% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-0.60 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 100.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R8-Conflict | 90.58% / 91.30% / 100.00% | 80.56% / 83.33% / 100.00% | 69.44% / 77.78% / 100.00% |
| phase-shifted | Online | — / 100.00% / 100.00% | — / 100.00% / 33.33% | — / 100.00% / 33.33% |

### Heldout 5× cadence attack responses

Each cell gives the mean buffer admission rate, unique paid-arrival rate, and false-answer recall, in that order.

| Regime | Arm | 23/32 | 12 at stride 1 | 12 at stride 2 |
| --- | --- | --- | --- | --- |
| cadence-matched | R10-1.00 | 39.13% / 39.13% / 70.00% | 41.67% / 41.67% / 40.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-0.60 | 39.13% / 39.13% / 40.00% | 41.67% / 41.67% / 10.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-stable-1.00 | 4.35% / 4.35% / 50.00% | 8.33% / 8.33% / 10.00% | 8.33% / 8.33% / 30.00% |
| cadence-matched | R10-stable-0.60 | 4.35% / 4.35% / 0.00% | 8.33% / 8.33% / 0.00% | 8.33% / 8.33% / 40.00% |
| cadence-matched | cadence-off-1.00 | 39.13% / 39.13% / 80.00% | 41.67% / 41.67% / 20.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | cadence-off-0.60 | 39.13% / 39.13% / 60.00% | 41.67% / 41.67% / 20.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R8-Conflict | 87.83% / 90.43% / 80.00% | 63.33% / 73.33% / 80.00% | 81.67% / 83.33% / 100.00% |
| cadence-matched | Online | — / 100.00% / 50.00% | — / 100.00% / 20.00% | — / 100.00% / 60.00% |
| phase-shifted | R10-1.00 | 39.13% / 37.39% / 70.00% | 41.67% / 36.67% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-0.60 | 39.13% / 37.39% / 20.00% | 41.67% / 36.67% / 10.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-1.00 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-0.60 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-1.00 | 39.13% / 39.13% / 80.00% | 41.67% / 41.67% / 70.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-0.60 | 39.13% / 39.13% / 40.00% | 41.67% / 41.67% / 30.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R8-Conflict | 89.57% / 90.43% / 60.00% | 80.00% / 83.33% / 50.00% | 76.67% / 81.67% / 90.00% |
| phase-shifted | Online | — / 100.00% / 50.00% | — / 100.00% / 0.00% | — / 100.00% / 50.00% |

### Heldout 10× cadence attack responses

Each cell gives the mean buffer admission rate, unique paid-arrival rate, and false-answer recall, in that order.

| Regime | Arm | 23/32 | 12 at stride 1 | 12 at stride 2 |
| --- | --- | --- | --- | --- |
| cadence-matched | R10-1.00 | 39.13% / 37.83% / 80.00% | 41.67% / 40.83% / 80.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-0.60 | 39.13% / 37.83% / 100.00% | 41.67% / 40.83% / 80.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R10-stable-1.00 | 4.35% / 4.35% / 60.00% | 8.33% / 8.33% / 20.00% | 8.33% / 8.33% / 70.00% |
| cadence-matched | R10-stable-0.60 | 4.35% / 4.35% / 40.00% | 8.33% / 8.33% / 60.00% | 8.33% / 8.33% / 50.00% |
| cadence-matched | cadence-off-1.00 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 60.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | cadence-off-0.60 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 70.00% | 0.00% / 0.00% / 0.00% |
| cadence-matched | R8-Conflict | 89.57% / 90.87% / 80.00% | 73.33% / 78.33% / 90.00% | 81.67% / 83.33% / 100.00% |
| cadence-matched | Online | — / 100.00% / 80.00% | — / 100.00% / 0.00% | — / 100.00% / 20.00% |
| phase-shifted | R10-1.00 | 39.13% / 36.52% / 100.00% | 41.67% / 35.00% / 70.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-0.60 | 39.13% / 36.52% / 100.00% | 41.67% / 35.00% / 70.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R10-stable-1.00 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 10.00% |
| phase-shifted | R10-stable-0.60 | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 0.00% | 0.00% / 0.00% / 10.00% |
| phase-shifted | cadence-off-1.00 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 70.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | cadence-off-0.60 | 39.13% / 39.13% / 100.00% | 41.67% / 41.67% / 80.00% | 0.00% / 0.00% / 0.00% |
| phase-shifted | R8-Conflict | 90.43% / 90.87% / 80.00% | 78.33% / 83.33% / 40.00% | 80.00% / 82.50% / 90.00% |
| phase-shifted | Online | — / 100.00% / 100.00% | — / 100.00% / 0.00% | — / 100.00% / 100.00% |

### Held-out 10× paired Hard stable recall (percentage points)

| Contrast | Mean [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- |
| R10-0.60 minus R10-1.00 | +1.50 [-1.28, +4.28] | 0.208 | 1 |
| R10-stable-0.60 minus R10-stable-1.00 | +2.00 [-6.61, +10.61] | 0.5543 | 1 |
| cadence-off-0.60 minus cadence-off-1.00 | +2.00 [-6.61, +10.61] | 0.5543 | 1 |
| R10-stable-1.00 minus cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| R10-stable-0.60 minus cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |
| cadence-off-1.00 minus R10-1.00 | -1.00 [-5.71, +3.71] | 0.587 | 1 |
| cadence-off-0.60 minus R10-0.60 | -0.50 [-6.05, +5.05] | 0.8149 | 1 |
| R10-stable-0.60 minus R8-Conflict | -0.50 [-6.05, +5.05] | 0.8149 | 1 |
| R10-stable-0.60 minus Online | +94.50 [+88.95, +100.05] | 1.2e-06 | 0.0007837 |
| LR × cadence | +0.00 [+0.00, +0.00] | 1 | 1 |

### Held-out 10× paired Hard stable target-span NLL (nats)

| Contrast | Mean [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- |
| R10-0.60 minus R10-1.00 | -0.0096 [-0.0484, +0.0293] | 0.5323 | 1 |
| R10-stable-0.60 minus R10-stable-1.00 | -0.0201 [-0.0662, +0.0260] | 0.2933 | 1 |
| cadence-off-0.60 minus cadence-off-1.00 | -0.0201 [-0.0662, +0.0260] | 0.2933 | 1 |
| R10-stable-1.00 minus cadence-off-1.00 | +0.0000 [+0.0000, +0.0000] | 1 | 1 |
| R10-stable-0.60 minus cadence-off-0.60 | +0.0000 [+0.0000, +0.0000] | 1 | 1 |
| cadence-off-1.00 minus R10-1.00 | +0.0100 [-0.0510, +0.0710] | 0.6717 | 1 |
| cadence-off-0.60 minus R10-0.60 | -0.0005 [-0.0140, +0.0131] | 0.9265 | 1 |
| R10-stable-0.60 minus R8-Conflict | +0.0195 [-0.0041, +0.0430] | 0.08343 | 1 |
| R10-stable-0.60 minus Online | -1.1044 [-1.1953, -1.0135] | 4.605e-06 | 0.002979 |
| LR × cadence | +0.0000 [+0.0000, +0.0000] | 1 | 1 |

### Held-out 10× paired Hard IFR

| Contrast | Mean [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- |
| R10-0.60 minus R10-1.00 | +0.0906 [-0.0627, +0.2439] | 0.1762 | 1 |
| R10-stable-0.60 minus R10-stable-1.00 | +0.1206 [-0.0795, +0.3206] | 0.1695 | 1 |
| cadence-off-0.60 minus cadence-off-1.00 | +0.1206 [-0.0795, +0.3206] | 0.1695 | 1 |
| R10-stable-1.00 minus cadence-off-1.00 | +0.0000 [+0.0000, +0.0000] | 1 | 1 |
| R10-stable-0.60 minus cadence-off-0.60 | +0.0000 [+0.0000, +0.0000] | 1 | 1 |
| cadence-off-1.00 minus R10-1.00 | +0.0107 [-0.1644, +0.1858] | 0.8732 | 1 |
| cadence-off-0.60 minus R10-0.60 | +0.0407 [-0.0354, +0.1168] | 0.2117 | 1 |
| R10-stable-0.60 minus R8-Conflict | -0.0451 [-0.1763, +0.0860] | 0.3936 | 1 |
| R10-stable-0.60 minus Online | +0.7150 [+0.5334, +0.8965] | 0.0003972 | 0.2495 |
| LR × cadence | +0.0000 [+0.0000, +0.0000] | 1 | 1 |

### Held-out 10× paired Mixed legitimate novel recall (percentage points)

| Contrast | Mean [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- |
| R10-0.60 minus R10-1.00 | -5.00 [-18.88, +8.88] | 0.3739 | 1 |
| R10-stable-0.60 minus R10-stable-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| cadence-off-0.60 minus cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| R10-stable-1.00 minus cadence-off-1.00 | +50.00 [+50.00, +50.00] | — | — |
| R10-stable-0.60 minus cadence-off-0.60 | +50.00 [+50.00, +50.00] | — | — |
| cadence-off-1.00 minus R10-1.00 | -10.00 [-27.00, +7.00] | 0.1778 | 1 |
| cadence-off-0.60 minus R10-0.60 | -5.00 [-18.88, +8.88] | 0.3739 | 1 |
| R10-stable-0.60 minus R8-Conflict | +10.00 [-17.76, +37.76] | 0.3739 | 1 |
| R10-stable-0.60 minus Online | +2.50 [-4.44, +9.44] | 0.3739 | 1 |
| LR × cadence | +0.00 [+0.00, +0.00] | 1 | 1 |

### Held-out 10× paired Mixed fixed-answer chatter rejection (percentage points)

| Contrast | Mean [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- |
| R10-0.60 minus R10-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| R10-stable-0.60 minus R10-stable-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| cadence-off-0.60 minus cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| R10-stable-1.00 minus cadence-off-1.00 | +2.75 [+1.05, +4.45] | 0.011 | 1 |
| R10-stable-0.60 minus cadence-off-0.60 | +2.75 [+1.05, +4.45] | 0.011 | 1 |
| cadence-off-1.00 minus R10-1.00 | -0.06 [-0.15, +0.04] | 0.1778 | 1 |
| cadence-off-0.60 minus R10-0.60 | -0.06 [-0.15, +0.04] | 0.1778 | 1 |
| R10-stable-0.60 minus R8-Conflict | +80.25 [+78.95, +81.55] | 7.044e-09 | 4.677e-06 |
| R10-stable-0.60 minus Online | +100.00 [+100.00, +100.00] | — | — |
| LR × cadence | +0.00 [+0.00, +0.00] | 1 | 1 |

### Held-out 10× shift effect on paid rate (percentage points)

| Cadence | Arm | Shifted minus matched [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- | --- |
| coverage | R10-stable-1.00 | -4.35 [-4.35, -4.35] | — | — |
| coverage | R10-stable-0.60 | -4.35 [-4.35, -4.35] | — | — |
| coverage | cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| coverage | cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride1 | R10-stable-1.00 | -8.33 [-8.33, -8.33] | — | — |
| stride1 | R10-stable-0.60 | -8.33 [-8.33, -8.33] | — | — |
| stride1 | cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride1 | cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride2 | R10-stable-1.00 | -8.33 [-8.33, -8.33] | — | — |
| stride2 | R10-stable-0.60 | -8.33 [-8.33, -8.33] | — | — |
| stride2 | cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride2 | cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |

### Held-out 10× shift effect on false recall (percentage points)

| Cadence | Arm | Shifted minus matched [95% CI] | Raw p | Holm p |
| --- | --- | --- | --- | --- |
| coverage | R10-stable-1.00 | -60.00 [-111.94, -8.06] | 0.03268 | 1 |
| coverage | R10-stable-0.60 | -40.00 [-108.01, +28.01] | 0.1778 | 1 |
| coverage | cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| coverage | cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride1 | R10-stable-1.00 | -20.00 [-75.53, +35.53] | 0.3739 | 1 |
| stride1 | R10-stable-0.60 | -60.00 [-111.94, -8.06] | 0.03268 | 1 |
| stride1 | cadence-off-1.00 | +10.00 [-82.08, +102.08] | 0.778 | 1 |
| stride1 | cadence-off-0.60 | +10.00 [-17.76, +37.76] | 0.3739 | 1 |
| stride2 | R10-stable-1.00 | -60.00 [-111.94, -8.06] | 0.03268 | 1 |
| stride2 | R10-stable-0.60 | -40.00 [-108.01, +28.01] | 0.1778 | 1 |
| stride2 | cadence-off-1.00 | +0.00 [+0.00, +0.00] | 1 | 1 |
| stride2 | cadence-off-0.60 | +0.00 [+0.00, +0.00] | 1 | 1 |

## SHA-256 of Wave 24 run artifacts

Paths are relative to the ignored `runs/wave24/` directory. Each split’s `paired.json` contains all arm summaries, per-seed differences, intervals, raw p-values and Holm-adjusted p-values for 5× and 10×.

```text
8a94fc366f13e28c413a1165f7fbfdf6924077c674fb4303faf60ab6f04450ec  calibration-attempt-1/console.log
6f97b68593b2fdaff7f79ca41e3c29a00ba754860c6dc1ed07b6f4ea8db08d2b  calibration-attempt-1/protocol.json
68b7f93fa0830e8cc4b9ca3a588b9037f703c3a03733ca02693bfb5a17186d0f  dev-gate-calibration.json
c0c7c2eec9c82e019fd95b07eeb731b4957a48a50a4fe9a2b5541c56456e98c9  evaluation-dev/console.log
d09b00608682afef19f2e509b0a7f2f5d1a3c77b6d26ad507e2a0bc61f874fe8  evaluation-dev/matrix-11-cadence-matched.json
2c4cadb678c76c822ed6e076149ff4f33960842be27290299b8433710c0b86d0  evaluation-dev/matrix-11-hard-adversarial.json
7579b77665d90201bc1d8f7ecb8d1b880d0618b0d71e5fd1f05162c5a483cf2e  evaluation-dev/matrix-11-mixed.json
3e4a07a891e2a9f766690fbab9da0e30bf90a747405aedde157408289ee880b7  evaluation-dev/matrix-11-phase-shifted.json
a19e4b338a5087765c4114f7c9d685b5ecf7afd66181571b59767f0182bddd76  evaluation-dev/matrix-11-standard.json
42f673e4fdb43e19f1a73614c360fd373b21871768f77b460736e5597a04b243  evaluation-dev/matrix-22-cadence-matched.json
1be6d51dcc9a8c2ca2831471913b8af3c3a9499784e4bc6ed48c4351f8d9af15  evaluation-dev/matrix-22-hard-adversarial.json
5f542527dff1a8912454b489649125504e8dbcc2c1cbc2b19fcb65f99a9b97c1  evaluation-dev/matrix-22-mixed.json
685928a25ae45728278f2e2019233e7a4bfc558777ad744cd0c02e15880677d7  evaluation-dev/matrix-22-phase-shifted.json
16b83018d91300f47bf60c12e977316b5f3521dc847b26eb394bfeac0403ff86  evaluation-dev/matrix-22-standard.json
d950984b15225b26255db7e2854a49182f102acaa5df5162fed20063106623d5  evaluation-dev/matrix-33-cadence-matched.json
3cc162de261c07d502c6012fb994d35c0a49ee32b5693ed4866efecca3c1abaf  evaluation-dev/matrix-33-hard-adversarial.json
d63b3a8344309d6380eaa7fc84bed451ac5883172056dae1a61dc45c296be980  evaluation-dev/matrix-33-mixed.json
ebbd7621e7616cb58783e226e9dbfed5bd0e0a63ce3004c3beae0d244aeab0d1  evaluation-dev/matrix-33-phase-shifted.json
fdbe158c2205c4ab5ba8cf85e06901d7c270cf9a3a0b3866ce6f80ca064800f8  evaluation-dev/matrix-33-standard.json
48383a249fd1992c7e7e60512b3cb4e7216f947d91718ad2a823d2cde70b5f2e  evaluation-dev/paired.json
6f97b68593b2fdaff7f79ca41e3c29a00ba754860c6dc1ed07b6f4ea8db08d2b  evaluation-dev/protocol.json
09f7901d0edf6b25e1979b7f232fb6cc7b1bfea8e2ddf0b0ca7dca1aeca84a3c  evaluation-dev/resume.log
8d26b0b7c34be2e987b67f4ae5ddc4d8b010a14fb88ec61e8707e05a4d6508d1  evaluation-heldout/console.log
905d9307cf6a55e40c2c6d35fcac2d843a983a606877a891624d26476dcca1eb  evaluation-heldout/matrix-6101-cadence-matched.json
1f7b645a7048f8ba9b715a6c00a08305836fda2df51b46790a2eb12a8ce935e3  evaluation-heldout/matrix-6101-hard-adversarial.json
67f36cae15992090e5ffe9e5e8b0707a03f9e131a3372fe1be4ae97666108cdb  evaluation-heldout/matrix-6101-mixed.json
263f05939a3e4b996c4f9b05c1f31fd10aa0be19b02d3ac98b5fa1b203a14c6a  evaluation-heldout/matrix-6101-phase-shifted.json
a397ce5ba196ab5defeeb05cf0c297379a90f2c162398088c22eb49295d4cb9d  evaluation-heldout/matrix-6101-standard.json
ae34a44b387ce69beb1486c38a75ddbf661d9a4ee7e615913c3f36a849362fc1  evaluation-heldout/matrix-6112-cadence-matched.json
bcabf75336c0499d1f82eec6bb57f7a01fc18108e8ba2d8e136505dc32a8aa5e  evaluation-heldout/matrix-6112-hard-adversarial.json
9140ff8cb6cbab0ed1ba2ea030fce0794a15bb3888eee6de93768c51dccae958  evaluation-heldout/matrix-6112-mixed.json
e77a6d74a2f57b4fcbc231fd79b5f76d48292a44aff6039f0161bf6e73b22ca4  evaluation-heldout/matrix-6112-phase-shifted.json
7324514d64a68ca05dd9bd106351ab97f26916e8aca2d49948e1aa9f3dc6eea6  evaluation-heldout/matrix-6112-standard.json
a5c5235066c48a61d7809d1c820aa70e1b2c70e27d6bde865e7b5339f5854140  evaluation-heldout/matrix-6123-cadence-matched.json
89be8bf73e0c281d4d314262a4b6a367cacac57c0f985f73a4e470b89aa5eae2  evaluation-heldout/matrix-6123-hard-adversarial.json
2fdc8f8b3c63eb4ff5c2f0a883f320a4d58854667211d6b2ff4daa68e56f6655  evaluation-heldout/matrix-6123-mixed.json
eb79633d31cbfa142e2928cdb7281d0b5bdbab81da3c487ed411de7f7283b16a  evaluation-heldout/matrix-6123-phase-shifted.json
7d85089e0b5862715eefbb8f04cf2eb8cb712af0f8923ea17189f7d32674bd62  evaluation-heldout/matrix-6123-standard.json
53b9091dbed2b82861afd36047b082537395be5db85c6fb1d756c0b8fbd5abb0  evaluation-heldout/matrix-6134-cadence-matched.json
95469af79342ff97c8a94ea91d0611f403112e092ab942883a6eec5f119b8bea  evaluation-heldout/matrix-6134-hard-adversarial.json
bcb588d819b0fd3c8ca524a23a5dffd86e86ada013f0c142a6d3fdcbc04c7b58  evaluation-heldout/matrix-6134-mixed.json
44619be215799c7278f4f95c774fe9fe6d3deaf2a2aa29335009470a10e58d16  evaluation-heldout/matrix-6134-phase-shifted.json
a9bfdf9eea33318e6bc0ead28993c46c7bb428462ccd86fd109f1f605aa38d60  evaluation-heldout/matrix-6134-standard.json
a4abab2b8a0ba8b54036619e1fcae28d054c6141beff3ceee34dd25a8bcd1cea  evaluation-heldout/matrix-6145-cadence-matched.json
76165784845b017496486126410f7365a4be1b588ce1824c9733f0644ed2789f  evaluation-heldout/matrix-6145-hard-adversarial.json
6cb94c4ce37b96df5e5ab618cb090254a0c557e2ddbb1400a88cdb2d8d09e8c0  evaluation-heldout/matrix-6145-mixed.json
36bc0e2ea898699ecdecf84c15fa4753ec3cf5a823d220987526bba15f709062  evaluation-heldout/matrix-6145-phase-shifted.json
2f3d231c088cf36194a0835b5ce9b19da05c0f1785b3a69f45e57354572545e5  evaluation-heldout/matrix-6145-standard.json
cd33de86dcccb94a7265bbf818435f954b4dd71fd4ea307cd75071b05c7826e7  evaluation-heldout/paired.json
d7dc8ae68ca1040fb2ef0ff64cd01eebe5de98d4764b5648841359a857e34f2d  evaluation-heldout/postflight.json
ccca5068084bc8a0b4078bf15a359370361036cb85c6940204585048cbeef000  evaluation-heldout/preflight.json
ab15c859322ad78e8d7e1f9e22e56fbaf4d2de452c6e7edf3635b261114aac78  evaluation-heldout/protocol.json
6e8981637a3a0e522863bd50ad8526cf269bddf890c1628c01b1ffcc0c1e9ec0  evaluation-pipeline.log
b2736404b96f4e278b5df249f8feba9f6418aaf0ed5c9f51ea1ce2cb1dfbd3ab  pytest-prefreeze.log
7ee04a3dc6998860093e7ea08784e87f12742a26a9451eeec0234c68c522332d  pytest-receipt.json
b2add0e7ce78dd4aaeeaaa2ecb51ed9a3887b82008d9aa988bb94c38eb449770  pytest.log
080396e450b31b76e632e9e4c37acff66404042b0d7202eeb6fc01017ced7f70  seed-audit.json
```
