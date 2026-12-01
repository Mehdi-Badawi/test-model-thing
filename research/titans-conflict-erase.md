# CL Research Iteration #2 — Titans selective erase

The sweep found no improvement in the retention–reversal Pareto frontier. All six Titans configurations retained 100% unchanged-fact accuracy in every seed. Erase-on reversed 3 of 12 obsolete facts at each threshold, compared with 4 of 12 at threshold 0.00 and 5 of 12 at 0.02 and 0.05 with erase off. No seed gained reversals from erase. TMT0 reversed 10 of 12, with forgetting concentrated in seed 11.

The 0.05 erase-off condition reproduced the Iteration #1 headline metrics. The 0.02 erase-off condition had identical outcomes, and lowering the threshold to 0.00 reduced reversal. FormatControl produced zero forgetting and zero reversal across all 21 runs. The sweep gives no evidence that lowering the surprise threshold or enabling this erase rule improves revision on this task.

All Titans Shift runs reached 100% new-fact accuracy. Erase-on started higher on unseen new facts in seeds 11 and 22 (50% vs. 25%), so its raw gain was smaller. The mean Shift minus FormatControl new-fact gain was +75.0 pp for all six Titans conditions and +50.0 pp for TMT0.

## Protocol

- Base commit `6584463`. Seeds 11, 22, and 33. Each configuration used one 32-dimensional block and cross-entropy with the same AdamW schedule. TMT0 had 17,825 trainable parameters and Titans had 17,828 in every condition.
- Each seed received 1,536 warmup updates. Shift and FormatControl each resumed from the same checkpoint, including the optimizer and runtime state, for 768 additional updates. FormatControl kept each Shift record’s format and value and substituted a key whose association was already seen during warmup.
- Erase-on used `titans_erase_beta=1.0`. It scales the rank-one projection of memory and momentum by the pre-erase surprise gate and `clip(1 - alignment, 0, 1)`, where alignment is the dot product of the normalized predicted and observed values. This triggers on mismatches in adjacent-token associations, including ambiguous format-to-key transitions. Those transitions are a possible source of interference. The sweep used one nonzero beta and three seeds on a synthetic byte task.
- Forgetting is warmup accuracy minus post-arm accuracy on unchanged facts. Gain is post-arm accuracy minus warmup accuracy. Obsolete reversal counts cases where the old value ranked above the revised value at warmup and the revised value ranked above the old value after the arm. All four obsolete facts were eligible in every run.

## Three-seed means and sample standard deviations

| Condition | Arm | Unchanged forgetting (pp) | Obsolete reversal (%) | New-fact gain (pp) | Changed-fact gain (pp) |
|---|---|---:|---:|---:|---:|
| TMT0 | Shift | 16.7 ± 28.9 | 83.3 ± 14.4 | 41.7 ± 38.2 | 83.3 ± 14.4 |
| TMT0 | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | -8.3 ± 14.4 | 0.0 ± 0.0 |
| Titans 0.00 / off | Shift | 0.0 ± 0.0 | 33.3 ± 14.4 | 75.0 ± 0.0 | 33.3 ± 14.4 |
| Titans 0.00 / off | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 25.0 | 0.0 ± 0.0 |
| Titans 0.00 / on | Shift | 0.0 ± 0.0 | 25.0 ± 0.0 | 58.3 ± 14.4 | 25.0 ± 0.0 |
| Titans 0.00 / on | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | -16.7 ± 14.4 | 0.0 ± 0.0 |
| Titans 0.02 / off | Shift | 0.0 ± 0.0 | 41.7 ± 14.4 | 75.0 ± 0.0 | 41.7 ± 14.4 |
| Titans 0.02 / off | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 25.0 | 0.0 ± 0.0 |
| Titans 0.02 / on | Shift | 0.0 ± 0.0 | 25.0 ± 0.0 | 58.3 ± 14.4 | 25.0 ± 0.0 |
| Titans 0.02 / on | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | -16.7 ± 14.4 | 0.0 ± 0.0 |
| Titans 0.05 / off | Shift | 0.0 ± 0.0 | 41.7 ± 14.4 | 75.0 ± 0.0 | 41.7 ± 14.4 |
| Titans 0.05 / off | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 25.0 | 0.0 ± 0.0 |
| Titans 0.05 / on | Shift | 0.0 ± 0.0 | 25.0 ± 0.0 | 58.3 ± 14.4 | 25.0 ± 0.0 |
| Titans 0.05 / on | FormatControl | 0.0 ± 0.0 | 0.0 ± 0.0 | -16.7 ± 14.4 | 0.0 ± 0.0 |

## Per-seed results

| Condition | Seed | Shift forgetting (pp) | Shift reversed / eligible | Shift new gain (pp) | Shift changed gain (pp) | Control forgetting (pp) | Control reversed / eligible | Control new gain (pp) | Control changed gain (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TMT0 | 11 | +50 | 3/4 | 0 | +75 | 0 | 0/4 | -25 | 0 |
| TMT0 | 22 | 0 | 3/4 | +75 | +75 | 0 | 0/4 | 0 | 0 |
| TMT0 | 33 | 0 | 4/4 | +50 | +100 | 0 | 0/4 | 0 | 0 |
| Titans 0.00 / off | 11 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.00 / off | 22 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | +25 | 0 |
| Titans 0.00 / off | 33 | 0 | 2/4 | +75 | +50 | 0 | 0/4 | -25 | 0 |
| Titans 0.00 / on | 11 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | -25 | 0 |
| Titans 0.00 / on | 22 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.00 / on | 33 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | -25 | 0 |
| Titans 0.02 / off | 11 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.02 / off | 22 | 0 | 2/4 | +75 | +50 | 0 | 0/4 | +25 | 0 |
| Titans 0.02 / off | 33 | 0 | 2/4 | +75 | +50 | 0 | 0/4 | -25 | 0 |
| Titans 0.02 / on | 11 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | -25 | 0 |
| Titans 0.02 / on | 22 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.02 / on | 33 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | -25 | 0 |
| Titans 0.05 / off | 11 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.05 / off | 22 | 0 | 2/4 | +75 | +50 | 0 | 0/4 | +25 | 0 |
| Titans 0.05 / off | 33 | 0 | 2/4 | +75 | +50 | 0 | 0/4 | -25 | 0 |
| Titans 0.05 / on | 11 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | -25 | 0 |
| Titans 0.05 / on | 22 | 0 | 1/4 | +50 | +25 | 0 | 0/4 | 0 | 0 |
| Titans 0.05 / on | 33 | 0 | 1/4 | +75 | +25 | 0 | 0/4 | -25 | 0 |

## Reproduction

Host R WSL1 used Python 3.14.4, `mlx[cpu]` 0.32.5, pytest 9.2.0, and isolated GCC 15.2.0. The full suite passed all 91 tests.

```bash
export PATH="/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH"
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache TMPDIR=/var/tmp PYTHONPATH=./src
~/tmt-venv-cpu/bin/python -m pytest -q
~/tmt-venv-cpu/bin/python scripts/benchmark_titans.py
```
