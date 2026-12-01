# Three-tier continual memory

## Wake and sleep configuration

Set `consolidation.wake_threshold` to enable gated wake. The threshold is next-token negative log-likelihood (NLL) in nats. During wake the model advances its working state on every input and keeps slow parameters and the optimizer frozen. The caller resets working state at sequence boundaries and passes preceding tokens as `prefix` to `Consolidation.wake_step`.

The decoder predicts with slow logits plus the fast residual `M @ features`. Each gate uses the same normalized one-step cross-entropy update. An accepted update changes `M` and submits an episode with bounded context, target, pre-write arrival logits and post-write teacher logits to the wake reservoir.

| `wake_gate` | Admission rule |
| --- | --- |
| `raw_surprise` (default) | Arrival NLL exceeds `wake_threshold`. |
| `learnability_gain` | Arrival NLL passes the surprise threshold, the candidate step lowers NLL by at least `wake_min_gain` (0.75 nats), and its post-update NLL is at most `wake_max_post_loss` (2.0 nats). |
| `recurrence_surprise` | Arrival NLL passes the surprise threshold and the bounded context and target have been observed at least `wake_min_recurrence` times (2), including this arrival. Counts saturate at that threshold. The least recently observed entry is evicted at capacity. |
| `recurrence_learnability` | Before the recurrence threshold, apply the learnability gate. Once the pattern recurs, apply the surprise threshold to the slow prediction so a prior fast write cannot suppress replay of a pattern the slow model still finds surprising. |

The learnability trial measures in-sample improvement from one step. Its selectivity depends on the fast learning rate and confidence thresholds. Recurrence treats each exact context/target pair as a pattern, so changed wrappers or longer gaps can delay admission.

Set `sleep_distinct_wake` to replay one stored teacher per exact context and target before repeating the schedule. When several teachers match, the lowest teacher NLL for the observed target wins. This changes replay selection and keeps the configured update quota.

Gated sleep replays each episode from zero working state. Wake episodes use teacher KL and arrival KL, with the latter scaled by `p_arrival(target) ** (1 / temperature)` under `anchor_mode='surprise_gated'`. Set `three_tier_sleep_prior_ratio` to a fraction in `(0, 1)` and call `Consolidation.set_sleep_prior(prior)` before wake to register pre-wake anchors. Supply up to `capacity` `Episode` records with bounded contexts and float16 logits. Prior steps use arrival-logit KL with the configured anchor weight and remain within `sleep_steps`. The prior quota rounds to the nearest step, with at least one step per source when both are present. If wake admits zero episodes, the prior gets the full quota. Gated sleep clears `M`, wake episodes and recurrence counts on success. Registered prior anchors survive sleep and checkpoint round trips. For a resumed training run, register the prior anchors in the starting checkpoint.

## Matched-budget ablation

Each of seeds 11, 22 and 33 starts every arm from the same seed-specific warmup checkpoint. Warmup uses ten shuffled passes of prior clauses and routine chatter. The wake stream preserves the `bf0060e` protocol and has 32 fact targets, 32 format targets, 48 routine chatter targets and 16 one-off rare context/target pairs. Four wake keys share their spelling with prior keys and have opposing labels in a different scope. Four keys are novel. The two-choice accuracy probes use held-out wrappers and 16 prompts per scope. Chatter NLL uses the full vocabulary with a 3:1 routine-to-rare mix, also with held-out wrappers.

- **Online** takes 128 slow CE steps on wake targets.
- **CE Replay** interleaves 64 stratified wake targets and 64 prior clause targets. **FormatControl** spends all 128 steps on prior-only arrival KL. Both use the same prior clauses as balanced sleep, captured in the final two warmup passes.
- **Raw Surprise (wake-only)** reproduces the original full three-tier arm with 128 wake replay steps. **Raw Surprise (balanced)** uses the same wake gate and splits its 128 sleep steps into 80 prior and 48 wake. **Learnability Gain** and **Recurrence+Surprise** use that same split and change the wake gate.
- Every three-tier arm records a paired live-`M` probe and a reset-`M` probe before sleep, both at zero slow updates. It restores the live wake state for sleep and evaluates transfer with `M=0`. Those paired probes and wake-gate rates apply to the three-tier arms.

The raw gate uses a 1.0-nat threshold and all three-tier arms use a fast learning rate of 4.0. The settings use the same three seeds for exploration and reporting. The prior split was selected after comparing 50%, 62.5% and 75% prior shares. Candidate loss caps of 2 to 4 nats were inspected. Treat the comparison as evidence for this stream.

Wall time covers adaptation, including the reset for the reset probe. It excludes warmup, model reloads, checkpoints and evaluation. Throughput counts scored targets, excluding prefixes. The three-tier sleep rows count 128 wake arrivals plus 128 replay targets. Other rows count 128 scored targets. Each write or promotion rate divides admissions of that kind by arrivals of that kind. Fact precision divides fact admissions by all admissions. Every accepted write in these modes is also a reservoir promotion. The paired differences use wake accuracy in percentage points.

## Reproduce

Run from the repository root with a Python environment containing a compatible MLX build and pytest.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m tmt.runtime.three_tier_benchmark
PYTHONPATH=./src python -m tmt.runtime.three_tier_validation search-dev
PYTHONPATH=./src python -m tmt.runtime.three_tier_validation dev
PYTHONPATH=./src python -m tmt.runtime.three_tier_validation test
```

Add `--json` for per-seed counts, scores and sleep step allocations. The original benchmark verifies the optimizer-step budget and prints the tables before reporting the outcome checks via its exit status. The validation module accepts baseline results from the original revision with `--baseline-json`. Both modules remove their temporary warmup checkpoints automatically.

## Results

The original development run passed 128 tests and all benchmark outcome checks. Prior rehearsal raised raw surprise's mean prior retention from 54.17% to 93.75%, including a rise from 12.50% to 87.50% on seed 22. Both filtered wake gates rejected all 48 rare arrivals across the three seeds and improved fact precision among promotions.

The learnability arm matched CE Replay's mean prior retention at 87.50%. CE Replay retained 100% on seed 22, where learnability retained 87.50%. Learnability transferred 41.67 percentage points of wake accuracy after resetting the fast residual, and its final mean wake accuracy was 54.17%, compared with CE Replay's 58.33%. The filtered arms also had higher rare-chatter NLL, consistent with declining to memorize those targets.

Warmup prior accuracy 100.00 ± 0.00% and wake accuracy 12.50 ± 6.25%. Values use sample SD across 3 seeds.

### Across seeds

| Arm | Slow steps | Prior % | Wake % | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 128 | 25.00 ± 12.50 | 100.00 ± 0.00 | 0.89 ± 0.01 | 0.18 ± 0.09 | 3.02 ± 0.27 | 491.22 ± 2.57 | 0.26 ± 0.00 |
| CE Replay | 128 | 87.50 ± 12.50 | 58.33 ± 7.22 | 1.26 ± 0.25 | 0.26 ± 0.09 | 4.27 ± 1.25 | 486.08 ± 8.34 | 0.26 ± 0.00 |
| FormatControl | 128 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.27 ± 0.69 | 0.00 ± 0.00 | 29.10 ± 2.75 | 451.24 ± 1.98 | 0.28 ± 0.00 |
| 3-Tier Raw Surprise (wake-only) live | 0 | 22.92 ± 7.22 | 77.08 ± 15.73 | 2.15 ± 0.48 | 1.39 ± 0.50 | 4.42 ± 0.89 | 982.00 ± 27.50 | 0.13 ± 0.00 |
| 3-Tier Raw Surprise (wake-only) reset | 0 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.81 ± 0.73 | 0.00 ± 0.00 | 31.25 ± 2.94 | 981.55 ± 27.49 | 0.13 ± 0.00 |
| 3-Tier Raw Surprise (wake-only) | 128 | 54.17 ± 36.08 | 79.17 ± 19.09 | 1.32 ± 0.14 | 0.32 ± 0.11 | 4.34 ± 0.82 | 593.12 ± 6.93 | 0.43 ± 0.01 |
| 3-Tier Raw Surprise (balanced) live | 0 | 22.92 ± 7.22 | 77.08 ± 15.73 | 2.15 ± 0.48 | 1.39 ± 0.50 | 4.42 ± 0.89 | 980.33 ± 33.00 | 0.13 ± 0.00 |
| 3-Tier Raw Surprise (balanced) reset | 0 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.81 ± 0.73 | 0.00 ± 0.00 | 31.25 ± 2.94 | 979.93 ± 32.97 | 0.13 ± 0.00 |
| 3-Tier Raw Surprise (balanced) | 128 | 93.75 ± 6.25 | 54.17 ± 7.22 | 1.76 ± 0.14 | 0.72 ± 0.50 | 4.88 ± 1.88 | 607.39 ± 7.72 | 0.42 ± 0.01 |
| 3-Tier Learnability Gain live | 0 | 41.67 ± 19.09 | 70.83 ± 13.01 | 7.25 ± 1.11 | 0.02 ± 0.01 | 28.92 ± 4.48 | 1050.50 ± 49.41 | 0.12 ± 0.01 |
| 3-Tier Learnability Gain reset | 0 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.81 ± 0.73 | 0.00 ± 0.00 | 31.25 ± 2.94 | 1050.19 ± 49.43 | 0.12 ± 0.01 |
| 3-Tier Learnability Gain | 128 | 87.50 ± 0.00 | 54.17 ± 14.43 | 4.41 ± 0.92 | 0.15 ± 0.07 | 17.20 ± 3.68 | 619.93 ± 13.10 | 0.41 ± 0.01 |
| 3-Tier Recurrence+Surprise live | 0 | 31.25 ± 10.83 | 75.00 ± 12.50 | 6.31 ± 1.90 | 0.16 ± 0.10 | 24.77 ± 7.87 | 1117.25 ± 17.82 | 0.11 ± 0.00 |
| 3-Tier Recurrence+Surprise reset | 0 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.81 ± 0.73 | 0.00 ± 0.00 | 31.25 ± 2.94 | 1116.86 ± 17.82 | 0.11 ± 0.00 |
| 3-Tier Recurrence+Surprise | 128 | 91.67 ± 14.43 | 43.75 ± 16.54 | 3.84 ± 1.01 | 0.17 ± 0.25 | 14.86 ± 4.37 | 629.31 ± 4.56 | 0.41 ± 0.00 |

| Arm | Live minus reset (pp) | Sleep minus reset (pp) | Write routine % | Write rare % | Write fact % | Write format % | Write fact precision % | Promote routine % | Promote rare % | Promote fact % | Promote format % | Promote fact precision % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-Tier Raw Surprise (wake-only) | 64.58 ± 21.95 | 66.67 ± 15.73 | 29.86 ± 7.89 | 100.00 ± 0.00 | 53.12 ± 13.62 | 0.00 ± 0.00 | 35.64 ± 4.08 | 29.86 ± 7.89 | 100.00 ± 0.00 | 53.12 ± 13.62 | 0.00 ± 0.00 | 35.64 ± 4.08 |
| 3-Tier Raw Surprise (balanced) | 64.58 ± 21.95 | 41.67 ± 3.61 | 29.86 ± 7.89 | 100.00 ± 0.00 | 53.12 ± 13.62 | 0.00 ± 0.00 | 35.64 ± 4.08 | 29.86 ± 7.89 | 100.00 ± 0.00 | 53.12 ± 13.62 | 0.00 ± 0.00 | 35.64 ± 4.08 |
| 3-Tier Learnability Gain | 58.33 ± 7.22 | 41.67 ± 9.55 | 8.33 ± 7.51 | 0.00 ± 0.00 | 32.29 ± 16.04 | 0.00 ± 0.00 | 74.44 ± 13.47 | 8.33 ± 7.51 | 0.00 ± 0.00 | 32.29 ± 16.04 | 0.00 ± 0.00 | 74.44 ± 13.47 |
| 3-Tier Recurrence+Surprise | 62.50 ± 16.54 | 31.25 ± 10.83 | 5.56 ± 5.24 | 0.00 ± 0.00 | 35.42 ± 10.05 | 2.08 ± 1.80 | 80.95 ± 16.50 | 5.56 ± 5.24 | 0.00 ± 0.00 | 35.42 ± 10.05 | 2.08 ± 1.80 | 80.95 ± 16.50 |

### Seed 11

Warmup prior 100.00%, wake 6.25%.

| Arm | Slow steps | Prior % | Wake % | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 128 | 37.50 | 100.00 | 0.89 | 0.08 | 3.33 | 488.54 | 0.26 |
| CE Replay | 128 | 75.00 | 62.50 | 1.53 | 0.16 | 5.65 | 476.57 | 0.27 |
| FormatControl | 128 | 100.00 | 6.25 | 7.15 | 0.00 | 28.59 | 450.88 | 0.28 |
| 3-Tier Raw Surprise (wake-only) live | 0 | 18.75 | 93.75 | 2.59 | 1.65 | 5.43 | 978.53 | 0.13 |
| 3-Tier Raw Surprise (wake-only) reset | 0 | 100.00 | 6.25 | 7.68 | 0.00 | 30.70 | 978.07 | 0.13 |
| 3-Tier Raw Surprise (wake-only) | 128 | 75.00 | 75.00 | 1.19 | 0.36 | 3.69 | 594.02 | 0.43 |
| 3-Tier Raw Surprise (balanced) live | 0 | 18.75 | 93.75 | 2.59 | 1.65 | 5.43 | 984.47 | 0.13 |
| 3-Tier Raw Surprise (balanced) reset | 0 | 100.00 | 6.25 | 7.68 | 0.00 | 30.70 | 984.17 | 0.13 |
| 3-Tier Raw Surprise (balanced) | 128 | 100.00 | 50.00 | 1.63 | 0.69 | 4.42 | 609.88 | 0.42 |
| 3-Tier Learnability Gain live | 0 | 62.50 | 56.25 | 6.18 | 0.02 | 24.66 | 1068.37 | 0.12 |
| 3-Tier Learnability Gain reset | 0 | 100.00 | 6.25 | 7.68 | 0.00 | 30.70 | 1068.03 | 0.12 |
| 3-Tier Learnability Gain | 128 | 87.50 | 37.50 | 3.38 | 0.17 | 13.04 | 622.66 | 0.41 |
| 3-Tier Recurrence+Surprise live | 0 | 25.00 | 87.50 | 4.12 | 0.27 | 15.69 | 1131.78 | 0.11 |
| 3-Tier Recurrence+Surprise reset | 0 | 100.00 | 6.25 | 7.68 | 0.00 | 30.70 | 1131.37 | 0.11 |
| 3-Tier Recurrence+Surprise | 128 | 100.00 | 31.25 | 3.05 | 0.04 | 12.08 | 631.88 | 0.41 |

| Arm | Live minus reset (pp) | Sleep minus reset (pp) | Write routine % | Write rare % | Write fact % | Write format % | Write fact precision % | Promote routine % | Promote rare % | Promote fact % | Promote format % | Promote fact precision % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-Tier Raw Surprise (wake-only) | 87.50 | 68.75 | 33.33 | 100.00 | 46.88 | 0.00 | 31.91 | 33.33 | 100.00 | 46.88 | 0.00 | 31.91 |
| 3-Tier Raw Surprise (balanced) | 87.50 | 43.75 | 33.33 | 100.00 | 46.88 | 0.00 | 31.91 | 33.33 | 100.00 | 46.88 | 0.00 | 31.91 |
| 3-Tier Learnability Gain | 50.00 | 31.25 | 6.25 | 0.00 | 18.75 | 0.00 | 66.67 | 6.25 | 0.00 | 18.75 | 0.00 | 66.67 |
| 3-Tier Recurrence+Surprise | 81.25 | 25.00 | 6.25 | 0.00 | 31.25 | 3.12 | 71.43 | 6.25 | 0.00 | 31.25 | 3.12 | 71.43 |

### Seed 22

Warmup prior 100.00%, wake 18.75%.

| Arm | Slow steps | Prior % | Wake % | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 128 | 25.00 | 100.00 | 0.89 | 0.23 | 2.88 | 491.48 | 0.26 |
| CE Replay | 128 | 100.00 | 50.00 | 1.05 | 0.31 | 3.25 | 489.50 | 0.26 |
| FormatControl | 128 | 100.00 | 18.75 | 8.02 | 0.00 | 32.06 | 453.37 | 0.28 |
| 3-Tier Raw Surprise (wake-only) live | 0 | 31.25 | 62.50 | 1.64 | 0.82 | 4.09 | 1011.07 | 0.13 |
| 3-Tier Raw Surprise (wake-only) reset | 0 | 100.00 | 18.75 | 8.60 | 0.00 | 34.42 | 1010.62 | 0.13 |
| 3-Tier Raw Surprise (wake-only) | 128 | 12.50 | 100.00 | 1.46 | 0.20 | 5.26 | 599.55 | 0.43 |
| 3-Tier Raw Surprise (balanced) live | 0 | 31.25 | 62.50 | 1.64 | 0.82 | 4.09 | 1011.07 | 0.13 |
| 3-Tier Raw Surprise (balanced) reset | 0 | 100.00 | 18.75 | 8.60 | 0.00 | 34.42 | 1010.58 | 0.13 |
| 3-Tier Raw Surprise (balanced) | 128 | 87.50 | 62.50 | 1.91 | 0.23 | 6.94 | 613.57 | 0.42 |
| 3-Tier Learnability Gain live | 0 | 37.50 | 81.25 | 8.40 | 0.01 | 33.58 | 1088.50 | 0.12 |
| 3-Tier Learnability Gain reset | 0 | 100.00 | 18.75 | 8.60 | 0.00 | 34.42 | 1088.21 | 0.12 |
| 3-Tier Learnability Gain | 128 | 87.50 | 62.50 | 5.16 | 0.20 | 20.03 | 631.46 | 0.41 |
| 3-Tier Recurrence+Surprise live | 0 | 43.75 | 75.00 | 7.34 | 0.17 | 28.84 | 1122.61 | 0.11 |
| 3-Tier Recurrence+Surprise reset | 0 | 100.00 | 18.75 | 8.60 | 0.00 | 34.42 | 1122.22 | 0.11 |
| 3-Tier Recurrence+Surprise | 128 | 75.00 | 62.50 | 3.50 | 0.46 | 12.60 | 632.00 | 0.41 |

| Arm | Live minus reset (pp) | Sleep minus reset (pp) | Write routine % | Write rare % | Write fact % | Write format % | Write fact precision % | Promote routine % | Promote rare % | Promote fact % | Promote format % | Promote fact precision % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-Tier Raw Surprise (wake-only) | 43.75 | 81.25 | 20.83 | 100.00 | 43.75 | 0.00 | 35.00 | 20.83 | 100.00 | 43.75 | 0.00 | 35.00 |
| 3-Tier Raw Surprise (balanced) | 43.75 | 43.75 | 20.83 | 100.00 | 43.75 | 0.00 | 35.00 | 20.83 | 100.00 | 43.75 | 0.00 | 35.00 |
| 3-Tier Learnability Gain | 62.50 | 43.75 | 2.08 | 0.00 | 28.12 | 0.00 | 90.00 | 2.08 | 0.00 | 28.12 | 0.00 | 90.00 |
| 3-Tier Recurrence+Surprise | 56.25 | 43.75 | 0.00 | 0.00 | 28.12 | 0.00 | 100.00 | 0.00 | 0.00 | 28.12 | 0.00 | 100.00 |

### Seed 33

Warmup prior 100.00%, wake 12.50%.

| Arm | Slow steps | Prior % | Wake % | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Online | 128 | 12.50 | 100.00 | 0.88 | 0.22 | 2.84 | 493.65 | 0.26 |
| CE Replay | 128 | 87.50 | 62.50 | 1.21 | 0.32 | 3.90 | 492.18 | 0.26 |
| FormatControl | 128 | 100.00 | 12.50 | 6.66 | 0.00 | 26.64 | 449.46 | 0.28 |
| 3-Tier Raw Surprise (wake-only) live | 0 | 18.75 | 75.00 | 2.22 | 1.71 | 3.75 | 956.40 | 0.13 |
| 3-Tier Raw Surprise (wake-only) reset | 0 | 100.00 | 12.50 | 7.15 | 0.00 | 28.62 | 955.96 | 0.13 |
| 3-Tier Raw Surprise (wake-only) | 128 | 75.00 | 62.50 | 1.32 | 0.40 | 4.06 | 585.78 | 0.44 |
| 3-Tier Raw Surprise (balanced) live | 0 | 18.75 | 75.00 | 2.22 | 1.71 | 3.75 | 945.46 | 0.14 |
| 3-Tier Raw Surprise (balanced) reset | 0 | 100.00 | 12.50 | 7.15 | 0.00 | 28.62 | 945.04 | 0.14 |
| 3-Tier Raw Surprise (balanced) | 128 | 93.75 | 50.00 | 1.74 | 1.23 | 3.27 | 598.74 | 0.43 |
| 3-Tier Learnability Gain live | 0 | 25.00 | 75.00 | 7.16 | 0.04 | 28.54 | 994.64 | 0.13 |
| 3-Tier Learnability Gain reset | 0 | 100.00 | 12.50 | 7.15 | 0.00 | 28.62 | 994.31 | 0.13 |
| 3-Tier Learnability Gain | 128 | 87.50 | 62.50 | 4.69 | 0.07 | 18.53 | 605.69 | 0.42 |
| 3-Tier Recurrence+Surprise live | 0 | 25.00 | 62.50 | 7.48 | 0.06 | 29.76 | 1097.37 | 0.12 |
| 3-Tier Recurrence+Surprise reset | 0 | 100.00 | 12.50 | 7.15 | 0.00 | 28.62 | 1096.98 | 0.12 |
| 3-Tier Recurrence+Surprise | 128 | 100.00 | 37.50 | 4.98 | 0.01 | 19.90 | 624.05 | 0.41 |

| Arm | Live minus reset (pp) | Sleep minus reset (pp) | Write routine % | Write rare % | Write fact % | Write format % | Write fact precision % | Promote routine % | Promote rare % | Promote fact % | Promote format % | Promote fact precision % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3-Tier Raw Surprise (wake-only) | 62.50 | 50.00 | 35.42 | 100.00 | 68.75 | 0.00 | 40.00 | 35.42 | 100.00 | 68.75 | 0.00 | 40.00 |
| 3-Tier Raw Surprise (balanced) | 62.50 | 37.50 | 35.42 | 100.00 | 68.75 | 0.00 | 40.00 | 35.42 | 100.00 | 68.75 | 0.00 | 40.00 |
| 3-Tier Learnability Gain | 62.50 | 50.00 | 16.67 | 0.00 | 50.00 | 0.00 | 66.67 | 16.67 | 0.00 | 50.00 | 0.00 | 66.67 |
| 3-Tier Recurrence+Surprise | 50.00 | 25.00 | 10.42 | 0.00 | 46.88 | 3.12 | 71.43 | 10.42 | 0.00 | 46.88 | 3.12 | 71.43 |

### Outcome checks

| Check | Passing seeds |
| --- | --- |
| Prior warmup >= 75% | 11, 22, 33 |
| Balanced raw retains at least as much prior as wake-only raw | 11, 22, 33 |
| Learnability blocks rare chatter and favors facts over routine chatter | 11, 22, 33 |
| Recurrence blocks rare chatter and favors facts over routine chatter | 11, 22, 33 |
| Learnability live minus reset wake accuracy >= 25 pp | 11, 22, 33 |
| Learnability post-sleep wake transfer >= 12.5 pp | 11, 22, 33 |

| Learnability prior retention minus CE Replay | Percentage points |
| --- | --- |
| Seed 11 | +12.50 |
| Seed 22 | -12.50 |
| Seed 33 | +0.00 |
| Mean ± sample SD | 0.00 ± 12.50 |

## Development selection and held-out protocol

The frozen comparison uses revision `1f253adf8281cb78f06fb087d21fd1033921e41c`. The three balanced baseline arms keep the original 80 prior and 48 wake sleep steps and original gate settings. The remaining original arms provide matched-budget controls. Development used seeds 11, 22 and 33. The test split reserves seeds 44, 55, 66, 77 and 88 for the original comparison and one evaluation of the selected recovery configuration.

The development search evaluated 90 configurations of the two-stage gate across surprise thresholds, sleep allocations, fast learning rates, teacher weights and distinct wake replay. Selection first required zero rare writes, more than 55% fact writes and at least 85% mean post-sleep prior accuracy. Within that set, it maximized mean wake accuracy, using prior accuracy and fact write rate as tie-breakers. Fourteen configurations qualified. The best reached 68.75% wake accuracy. The highest-wake arm among all rare-free configurations above the write target reached 81.25% wake accuracy with 66.67% prior accuracy.

The selected arm uses `recurrence_learnability`, a 0.5-nat surprise threshold, a fast learning rate of 4.0, wake teacher weight of 0.25, and 94 prior plus 34 wake replay steps. It uses the default 0.75-nat gain, 2.0-nat post-update cap, two observations for recurrence, and ordinary wake replay. Wake sees the bounded input context, the observed next token and model predictions. Category annotations are read for metrics after each wake decision.
