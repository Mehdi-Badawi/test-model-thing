# Wave 16 Titans conflict erasure ablation

On held-out seeds, the prediction-based detector reached 97.9% F1 through night 8. At 8N, both masking and active erasure yielded +5 pp in revised-fact accuracy over their matched controls (one additional corrected fact each across 20 held-out revised facts, seed-driven — Seed 77 for mask@beta=0 and erase-without-mask, Seed 44 for erase-with-mask, SD 11.18 pp, not statistically distinguishable). The combined arm reached 90%, compared with 80% for scoped KL. `Erase + mask` and `Mask only` tied at 88.06% on 8N latest-fact accuracy. At 4N, masking with erasure yielded a 0 pp held-out revised-fact delta. On dev, mask@beta=0 yielded -8.33 pp at 4N and +8.33 pp at 8N. Direct memory reads improved the weakest Wake teacher, seed 88, from 38.28% to 70.31% on night 8. Its latest-fact morning accuracy still ranged from 50.00% to 54.17% across arms.

## Protocol

Host R ran MLX CPU 0.32.5 using the 8, 16, 32 and 64-token Titans buckets from base commit `f999b2c53209214db55fc697b37425083f970fc1`. Dev seeds were 11, 22 and 33. The held-out seeds were 44, 55, 66, 77 and 88. The 4N run is the first four nights of the 8N stream. The dev and held-out splits share the same synthetic entity pool outside the pretraining entity set. They are separated by seed only.

Each night presents 16 facts in four independent contexts. Each context contains all four values and ends with 32 distractor tokens. After night 1, every night contains eight novel entities, four unchanged repeats and four revised repeats. Each revised entity is paired with an unchanged entity with the same previous value and last-seen night. Groups and support order are shuffled. All arms share the same source weights, facts, wrapper schedule, noise and pre-arrival conflict flags.

A frozen reference model saves the memory and momentum read vectors for each observed entity, averaged over its eight Wake presentations. At the next arrival, exact entity ID routes to the stored vectors. A weight-only readout (decoder bias dropped) scores the four values from the prior memory read. `Decoder.decode` is `nn.Linear(dim, vocab, bias=True)`. A flag requires a routed trace and a top predicted logit strictly greater than the logit of the observed value token. The `margin` calculation assumes the observed token is in `VALUES`. The detector reads the bank before the current context writes. Historical values and revision status are used for scoring and dev calibration. At inference the detector consumes the prior model read and the currently observed token.

All arms bind the same past reads to the current keys with a ridge-regularized dual basis. Active erasure subtracts a rank-one contribution from both memory and momentum per flagged key, scaled by beta, before processing the new context. The Sleep mask multiplies the flagged prior prediction's unnormalized probability by 0.10 before renormalization. Each arm takes 64 scoped KL updates per night, with two 16-row replay batches per update. Only current entity embeddings can move. All arm-nights passed the zero-logit-drift check for untouched prior entities. Morning probes start in fresh state with the fast path disabled and use four wrapper pairs absent from training.

These estimates apply to a growing, externally routed reference bank and a four-value synthetic stream. Its exact lookup makes novel-key false positives zero by construction. Each night reconstructs incoming fast state from the common reference reads. The evaluated arms carry their own slow weights across nights.

## M1. Revision detection with unchanged repeats

Counts appear once per arriving entity and are pooled over seeds and nights through the named endpoint. The Seen ID baseline flags every repeat. Its false positives are unchanged repeats.

| Split | Through night | Detector | TP | FP | FN | TN | Precision % | Recall % | F1 % | Novel FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 4 | Seen ID | 36 | 36 | 0 | 0 | 50.0 | 100.0 | 66.7 | 0 |
| Dev | 4 | Tier-2 read | 36 | 0 | 0 | 36 | 100.0 | 100.0 | 100.0 | 0 |
| Dev | 8 | Seen ID | 84 | 84 | 0 | 0 | 50.0 | 100.0 | 66.7 | 0 |
| Dev | 8 | Tier-2 read | 84 | 0 | 0 | 84 | 100.0 | 100.0 | 100.0 | 0 |
| Held-out | 4 | Seen ID | 60 | 60 | 0 | 0 | 50.0 | 100.0 | 66.7 | 0 |
| Held-out | 4 | Tier-2 read | 59 | 2 | 1 | 58 | 96.7 | 98.3 | 97.5 | 0 |
| Held-out | 8 | Seen ID | 140 | 140 | 0 | 0 | 50.0 | 100.0 | 66.7 | 0 |
| Held-out | 8 | Tier-2 read | 137 | 3 | 3 | 137 | 97.9 | 97.9 | 97.9 | 0 |

On dev, margin thresholds 0 and 0.10 both reached 100% F1. The tie-break selected 0. Thresholds 0.25, 0.50 and 1.00 reached 93.0%, 81.7% and 68.8% F1. The final rule flags a disagreement with the memory read's top prediction.

## M2. Four-arm ablation

The table gives seed means at the specified night. Wake is current-fact teacher accuracy before Sleep masking. All other columns use morning inference at M=0. Latest counts each entity once using its current value. Current covers that night's arrivals. Revised and unchanged repeat are subsets of current. Obsolete scores the previous value on the revised entities, where lower is better.

| Split | Night | Arm | Wake % | Latest % | Current % | Revised % | Unchanged repeat % | Novel % | Obsolete % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 4 | Scoped KL | 96.09 | 94.17 | 89.58 | 83.33 | 83.33 | 95.83 | 16.67 |
| Dev | 4 | Mask only | 96.35 | 93.33 | 87.50 | 75.00 | 83.33 | 95.83 | 25.00 |
| Dev | 4 | Erase + mask | 99.22 | 95.83 | 91.67 | 83.33 | 91.67 | 95.83 | 16.67 |
| Dev | 4 | Erase only | 98.44 | 95.83 | 91.67 | 83.33 | 91.67 | 95.83 | 16.67 |
| Dev | 8 | Scoped KL | 100.00 | 91.67 | 93.75 | 83.33 | 100.00 | 95.83 | 16.67 |
| Dev | 8 | Mask only | 99.48 | 93.06 | 97.92 | 91.67 | 100.00 | 100.00 | 8.33 |
| Dev | 8 | Erase + mask | 100.00 | 93.52 | 97.92 | 91.67 | 100.00 | 100.00 | 8.33 |
| Dev | 8 | Erase only | 100.00 | 93.06 | 95.83 | 91.67 | 100.00 | 95.83 | 8.33 |
| Held-out | 4 | Scoped KL | 90.78 | 88.00 | 85.00 | 65.00 | 90.00 | 92.50 | 30.00 |
| Held-out | 4 | Mask only | 90.78 | 88.50 | 86.25 | 70.00 | 90.00 | 92.50 | 20.00 |
| Held-out | 4 | Erase + mask | 91.56 | 89.00 | 87.50 | 75.00 | 95.00 | 90.00 | 15.00 |
| Held-out | 4 | Erase only | 91.25 | 88.50 | 87.50 | 75.00 | 95.00 | 90.00 | 20.00 |
| Held-out | 8 | Scoped KL | 93.12 | 86.39 | 85.00 | 80.00 | 90.00 | 85.00 | 15.00 |
| Held-out | 8 | Mask only | 93.75 | 88.06 | 86.25 | 85.00 | 90.00 | 85.00 | 5.00 |
| Held-out | 8 | Erase + mask | 95.00 | 88.06 | 87.50 | 90.00 | 90.00 | 85.00 | 0.00 |
| Held-out | 8 | Erase only | 94.38 | 87.22 | 86.25 | 85.00 | 90.00 | 85.00 | 0.00 |

Dev beta selection averaged paired erasure effects on revised and unchanged-repeat accuracy across both masking conditions, both endpoints and all three dev seeds. Candidates 0.25, 0.50 and 1.00 scored +2.08, +3.12 and +4.17 points. The freeze used beta 1.00 for both active arms.

At held-out 4N, both erase arms scored 90.0% on novel entities versus 92.5% in both arms without erasure, a drop of one fact across 40 novel arrivals.

The paired contrasts below give mean and sample SD across seeds. Interaction is the change in the masking effect when erasure is enabled. At 4N, masking alone added 5 points on revised facts and erasure alone added 10. With masking already enabled, erasure added 5 revised-fact points at both endpoints. At 8N, both main effects on revised facts were +5 points and the interaction averaged zero. The combined arm tied mask-only on latest-fact accuracy at 8N. Each held-out endpoint contains 20 revised facts across five seeds. A 5-point mean difference corresponds to one additional corrected fact across those seeds. The two endpoints share the same training prefix.

| Split | Night | Paired contrast | Latest pp | Revised pp | Unchanged repeat pp |
| --- | --- | --- | --- | --- | --- |
| Dev | 4 | Mask at beta=0 | -0.83 ± 1.44 | -8.33 ± 14.43 | +0.00 ± 0.00 |
| Dev | 4 | Mask with erase | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Dev | 4 | Erase with mask | +2.50 ± 2.50 | +8.33 ± 14.43 | +8.33 ± 14.43 |
| Dev | 4 | Erase without mask | +1.67 ± 2.89 | +0.00 ± 0.00 | +8.33 ± 14.43 |
| Dev | 4 | Interaction | +0.83 ± 1.44 | +8.33 ± 14.43 | +0.00 ± 0.00 |
| Dev | 8 | Mask at beta=0 | +1.39 ± 1.39 | +8.33 ± 14.43 | +0.00 ± 0.00 |
| Dev | 8 | Mask with erase | +0.46 ± 0.80 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Dev | 8 | Erase with mask | +0.46 ± 0.80 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Dev | 8 | Erase without mask | +1.39 ± 1.39 | +8.33 ± 14.43 | +0.00 ± 0.00 |
| Dev | 8 | Interaction | -0.93 ± 0.80 | -8.33 ± 14.43 | +0.00 ± 0.00 |
| Held-out | 4 | Mask at beta=0 | +0.50 ± 1.12 | +5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 4 | Mask with erase | +0.50 ± 1.12 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Held-out | 4 | Erase with mask | +0.50 ± 1.12 | +5.00 ± 11.18 | +5.00 ± 11.18 |
| Held-out | 4 | Erase without mask | +0.50 ± 2.09 | +10.00 ± 13.69 | +5.00 ± 11.18 |
| Held-out | 4 | Interaction | +0.00 ± 1.77 | -5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 8 | Mask at beta=0 | +1.67 ± 1.81 | +5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 8 | Mask with erase | +0.83 ± 1.24 | +5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 8 | Erase with mask | +0.00 ± 1.70 | +5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 8 | Erase without mask | +0.83 ± 1.24 | +5.00 ± 11.18 | +0.00 ± 0.00 |
| Held-out | 8 | Interaction | -0.83 ± 1.86 | +0.00 ± 17.68 | +0.00 ± 0.00 |

### Paired revised-fact changes by seed

| Split | Night | Seed | Mask at beta=0 pp | Erase without mask pp | Erase with mask pp |
| --- | --- | --- | --- | --- | --- |
| Dev | 4 | 11 | +0.00 | +0.00 | +0.00 |
| Dev | 4 | 22 | +0.00 | +0.00 | +0.00 |
| Dev | 4 | 33 | -25.00 | +0.00 | +25.00 |
| Dev | 8 | 11 | +0.00 | +0.00 | +0.00 |
| Dev | 8 | 22 | +25.00 | +25.00 | +0.00 |
| Dev | 8 | 33 | +0.00 | +0.00 | +0.00 |
| Held-out | 4 | 44 | +0.00 | +0.00 | +0.00 |
| Held-out | 4 | 55 | +0.00 | +0.00 | +0.00 |
| Held-out | 4 | 66 | +0.00 | +25.00 | +25.00 |
| Held-out | 4 | 77 | +25.00 | +25.00 | +0.00 |
| Held-out | 4 | 88 | +0.00 | +0.00 | +0.00 |
| Held-out | 8 | 44 | +0.00 | +0.00 | +25.00 |
| Held-out | 8 | 55 | +0.00 | +0.00 | +0.00 |
| Held-out | 8 | 66 | +0.00 | +0.00 | +0.00 |
| Held-out | 8 | 77 | +25.00 | +25.00 | +0.00 |
| Held-out | 8 | 88 | +0.00 | +0.00 | +0.00 |

## M3. Seed-level Wake teacher diagnosis

The dev comparison used the original clipped pretraining and an equal-weight auxiliary loss on the incoming memory read. Both used the same 192 updates, batches of 48 episodes and random seeds. The auxiliary objective yielded 90.43%, 30.08% and 24.80% raw noisy Wake for seeds 11, 22 and 33. Original clipped pretraining yielded 95.31%, 94.14% and 69.14%. Seed 33's 96.29% direct read from the same original weights showed that the weaker standard query path left decodable content in memory.

The frozen intervention kept original pretraining. It reads memory with the write key before the query writes and substitutes relative scores among the four values from the weight-only readout (decoder bias dropped). The total probability of those values and the probabilities of every other token are preserved before masking. Each raw-to-direct pair below uses the same weights and context state in the Scoped KL arm. All four Sleep arms use the direct teacher, so the factorial results estimate erasure and masking effects conditional on that teacher.

Morning entries list Scoped KL, Mask only, Erase + mask and Erase only in that order.

| Split | Seed | N4 Wake % | N8 Wake % | N4 morning latest % | N8 morning latest % |
| --- | --- | --- | --- | --- | --- |
| Dev | 11 | 85.16 → 97.66 | 83.59 → 100.00 | 100.00 / 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 / 100.00 |
| Dev | 22 | 81.25 → 93.75 | 80.47 → 100.00 | 90.00 / 90.00 / 95.00 / 95.00 | 93.06 / 94.44 / 95.83 / 95.83 |
| Dev | 33 | 66.41 → 96.88 | 75.78 → 100.00 | 92.50 / 90.00 / 92.50 / 92.50 | 81.94 / 84.72 / 84.72 / 83.33 |
| Held-out | 44 | 78.12 → 99.22 | 87.50 → 97.66 | 95.00 / 95.00 / 95.00 / 95.00 | 94.44 / 95.83 / 97.22 / 94.44 |
| Held-out | 55 | 77.34 → 96.09 | 77.34 → 97.66 | 100.00 / 100.00 / 100.00 / 100.00 | 100.00 / 100.00 / 100.00 / 100.00 |
| Held-out | 66 | 80.47 → 100.00 | 85.16 → 100.00 | 95.00 / 95.00 / 97.50 / 97.50 | 97.22 / 97.22 / 98.61 / 98.61 |
| Held-out | 77 | 82.81 → 97.66 | 73.44 → 100.00 | 92.50 / 95.00 / 95.00 / 95.00 | 90.28 / 93.06 / 93.06 / 93.06 |
| Held-out | 88 | 30.47 → 60.94 | 38.28 → 70.31 | 57.50 / 57.50 / 57.50 / 55.00 | 50.00 / 54.17 / 51.39 / 50.00 |

The fixed-weight diagnostic below uses 512 fresh single-session episodes per condition. No support is the ordinary query from empty state. Entropy and memory norm refer to the 32-distractor condition. Seed 88 was weak even without distractors. Its noisy raw predictions were near uniform over four values (maximum entropy 1.386 nats), yet a direct key read decoded 84.18%. This localizes a substantial part of the failure to how the standard query path exposes memory to the decoder. The read intervention jointly changes key addressing, query writes and use of the decoder bias, so this test estimates their joint effect. Seed 88 remains the weakest end-to-end learner under the frozen settings.

| Split | Seed | Quiet Wake % | Noisy Wake % | Noisy key read % | No support % | Entropy (nats) | M norm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 11 | 96.48 | 95.31 | 99.61 | 24.61 | 0.945 | 2.432 |
| Dev | 22 | 94.53 | 94.14 | 99.02 | 25.39 | 1.197 | 3.036 |
| Dev | 33 | 73.24 | 69.14 | 96.29 | 20.31 | 1.370 | 2.374 |
| Held-out | 44 | 95.31 | 94.34 | 99.61 | 25.20 | 1.150 | 3.019 |
| Held-out | 55 | 95.31 | 94.73 | 98.63 | 24.22 | 1.206 | 2.019 |
| Held-out | 66 | 97.07 | 96.48 | 99.61 | 27.34 | 0.937 | 3.215 |
| Held-out | 77 | 96.68 | 96.68 | 99.41 | 23.05 | 1.160 | 3.138 |
| Held-out | 88 | 41.41 | 36.52 | 84.18 | 25.59 | 1.377 | 1.844 |

## Reproduction and provenance

Freeze commit `d027727e5ce2dcee28d442776b57c049e87fc50f`. The full WSL suite passed **191 tests in 96.01 s** before the freeze. The held-out runner used three independent CPU workers and completed in 266.90 s. The Windows PowerShell verification matched the clean checkout with the freeze before and after the held-out run.

Claude Sonnet 5.5 completed the cross-family audit `R-AUDIT-CLAUDE-TITANS-ERASE-ABLATION` with a verdict of **APPROVED WITH RESERVATIONS**. Its Host R WSL1 run reported **191 passed in 121.96s**.

Repo policy gitignores the raw JSON and JSONL run artifacts under `runs/wave16/*`. The headline tables rest on the frozen-run attestation and the SHA-256 fingerprints below. The exact CLI commands provide a way to reproduce the results from the freeze.

Run from the repository root in an MLX CPU environment configured with a working C++ toolchain.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
python scripts/benchmark_titans_conflict_ablation.py dev-teacher runs/wave16/dev-teacher.json
python scripts/benchmark_titans_conflict_ablation.py dev runs/wave16/dev.json
python scripts/benchmark_titans_conflict_ablation.py held-out runs/wave16/held-out.json --freeze d027727e5ce2dcee28d442776b57c049e87fc50f
```

The dev-teacher command reproduces the diagnostic comparisons in a single JSON object. The exploratory run recorded those comparisons as JSONL.

| Ignored artifact | SHA-256 |
| --- | --- |
| `runs/wave16/dev-teacher-exploration.jsonl` | `1982553ac194c2dc2e4a3c768501d83eb0d902f4cce02f4f2d7c7ea4c677068f` |
| `runs/wave16/dev.json` | `cc33dd8c2f4f9335d3615af218d28c38804afda7bd3ee90f40111a7708ae2958` |
| `runs/wave16/held-out.json` | `f67e168aa53cdf7cb33d6fd3eb3c30e9b53688052c4efe8ee5c01541d5a75c81` |

### Deferred beyond freeze `d027727`

At the freeze, the runner's `--freeze` check covered SHA format only. Live `HEAD` and clean-tree checks were performed separately in PowerShell. The CLI format check was subsequently tightened in `feat/titans-entity-free-erase`. Held-out seed stream tests, unit coverage for frozen-off `memory_read_weight=0.0`, and runner script tests remain deferred beyond `d027727`.
