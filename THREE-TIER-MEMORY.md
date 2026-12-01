# Three-tier continual memory

Enable the prototype by setting `consolidation.wake_threshold` in the model config. The benchmark uses 1.0 nat and sets `anchor_mode` to `surprise_gated`.

- **Working memory.** During gated wake, `tmt0` advances its decaying hidden state on every input, including tokens whose prediction surprise is too low to write. Reset recurrence at sequence boundaries with `Model.reset()`. Pass the preceding tokens as `prefix` to `Consolidation.wake_step` for the replay record. The recurrent state and wake memory survive a checkpoint round trip. The caller supplies the preceding tokens when continuing the stream.
- **Episodic memory.** For decoder feature vector $h$, the prediction is $z = z_{slow} + Mh$. Only when $-\log p(y) > \text{wake_threshold}$ does wake take a normalized cross-entropy gradient step on $M$ and record the bounded context, target, pre-write arrival logits and post-write teacher logits. It takes no optimizer steps. The reservoir caps stored episodes independently of the size of $M$.
- **Slow consolidation.** Gated sleep replays selected episodes from zero recurrent state and updates slow weights using teacher KL plus arrival-logit KL. The arrival KL weight is scaled by $p_{arrival}(y)^{1/T}$, so uncertain arrivals exert less anchoring force. The loss omits target cross-entropy. On success sleep zeros $M$ and drains the wake buffer. Replay truncates long sequences to the stored context window, whereas wake carries recurrence across the whole sequence. The benchmark uses contexts that fit within the window.

## Protocol

Each seed uses one warmup checkpoint with identical recurrent state, parameters, optimizer state and zero $M$ across all arms. Warmup uses ten shuffled passes over prior clauses and predictable chatter. The wake stream has 128 scored targets in four passes over scopes that share four keys with opposite correct labels, four novel keys, clause punctuation, 48 predictable chatter targets and 16 rare chatter targets. Accuracy is a two-choice test between `0` and `1` on 16 prompts per scope with a held-out wrapper. Chatter NLL uses the full vocabulary and the same 3:1 mixture of predictable and rare targets, also with the held-out wrapper.

Online takes one slow step per wake target. CE Replay interleaves 64 stratified wake targets and 64 prior clause targets at 1:1 with one slow step per target. FormatControl takes 128 anchor-only KL steps on prior clauses, using arrival logits captured in the final two warmup passes. Full 3-Tier takes 128 slow replay steps with the frozen-wake buffer. The two Wake-Tier2 rows are paired probes of that same wake run, before and after zeroing $M$, with zero slow steps in both. Full 3-Tier restores the live wake snapshot before sleep and is scored after sleep with $M=0$.

Timing covers adaptation phases and excludes warmup, checkpoint I/O and evaluation. Throughput counts scored targets per second and excludes prefix tokens. Full 3-Tier processes 256 targets across both phases. The other rows process 128 targets each.

## Host R WSL1 reproduction

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/python -m tmt.runtime.three_tier_benchmark
```

The full suite passed 115 tests on Host R WSL1. The benchmark uses seeds 11, 22 and 33. It prints all results before returning exit status 1 if any predefined check fails. Add `--json` for the full per-seed metrics. It removes its temporary warmup checkpoint automatically.

## Results

Warmup prior accuracy 100.00 ± 0.00% and wake-fact accuracy 12.50 ± 6.25%. Sample SD across 3 seeds.

| Arm | Slow updates | Prior accuracy (%) | Wake accuracy (%) | Chatter NLL | Routine NLL | Rare NLL | tok/s | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | 128 | 25.00 ± 12.50 | 100.00 ± 0.00 | 0.89 ± 0.01 | 0.18 ± 0.09 | 3.02 ± 0.27 | 473.26 ± 31.07 | 0.27 ± 0.02 |
| Wake-Tier2 live | 0 | 22.92 ± 7.22 | 77.08 ± 15.73 | 2.15 ± 0.48 | 1.39 ± 0.50 | 4.42 ± 0.89 | 985.62 ± 27.32 | 0.13 ± 0.00 |
| Wake-Tier2 reset | 0 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.81 ± 0.73 | 0.00 ± 0.00 | 31.25 ± 2.94 | 985.26 ± 27.24 | 0.13 ± 0.00 |
| Full 3-Tier | 128 | 54.17 ± 36.08 | 79.17 ± 19.09 | 1.32 ± 0.14 | 0.32 ± 0.11 | 4.34 ± 0.82 | 553.97 ± 65.31 | 0.47 ± 0.06 |
| CE Replay | 128 | 87.50 ± 12.50 | 58.33 ± 7.22 | 1.26 ± 0.25 | 0.26 ± 0.09 | 4.27 ± 1.25 | 470.41 ± 29.23 | 0.27 ± 0.02 |
| FormatControl | 128 | 100.00 ± 0.00 | 12.50 ± 6.25 | 7.27 ± 0.69 | 0.00 ± 0.00 | 29.10 ± 2.75 | 442.12 ± 6.38 | 0.29 ± 0.00 |

| Paired effect | Percentage points |
| --- | ---: |
| Live minus reset wake accuracy | 64.58 ± 21.95 |
| Post-sleep minus reset wake accuracy | 66.67 ± 15.73 |

| Seed | Live wake (%) | Reset wake (%) | Post-sleep wake (%) | Post-sleep prior (%) | Routine writes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 93.75% | 6.25% | 75.00% | 75.00% | 16/48 |
| 22 | 62.50% | 18.75% | 100.00% | 12.50% | 10/48 |
| 33 | 75.00% | 12.50% | 62.50% | 75.00% | 17/48 |

| Wake writes | Rate (%) |
| --- | ---: |
| fact | 53.12 ± 13.62 |
| format | 0.00 ± 0.00 |
| routine | 29.86 ± 7.89 |
| rare | 100.00 ± 0.00 |

| Predefined check | Passing seeds |
| --- | --- |
| prior warmup >= 75% | 11, 22, 33 |
| full sleep used the matched slow-update budget | 11, 22, 33 |
| paired M reset drop >= 25 pp | 11, 22, 33 |
| post-sleep transfer gain >= 12.5 pp | 11, 22, 33 |
| routine chatter write rate <= 25% and below fact rate | 22 |

The full arm acquired more wake facts than CE Replay on average and retained fewer prior facts. Seed 22 reached 100% wake accuracy after sleep and retained just 12.5% of prior facts. Online reached 100% wake accuracy on all seeds and averaged 25% prior retention. The paired reset and post-sleep transfer checks passed on all seeds. Routine-chatter selectivity passed only on seed 22, and the gate wrote every rare chatter target. Surprise alone did not reliably distinguish relevance from novelty.
