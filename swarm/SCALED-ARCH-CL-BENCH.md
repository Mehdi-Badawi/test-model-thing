# Scaled matched-parameter architecture and continual learning benchmark

The three-seed run used seeds 11, 22, and 33 on Host R, Ubuntu WSL1, Python 3.14.4, and MLX CPU 0.32.5. It finished in 169.28 seconds. The full suite passed 208 tests in 73.14 seconds. The run used the existing runtime and made zero LLM API calls.

The four-layer calibration produced models between 263,169 and 263,681 trainable parameters. A shortened four-layer, one-seed smoke run took 87.3 seconds, so the full run used the two-layer CPU configuration. All five models used `dim=128`, `spread=16`, a byte tokenizer, cross-entropy, AdamW with learning rate 0.003, and `(B, T) = (16, 16)` for LM, warmup, Online, Replay, and FormatControl. The finished run's largest model was 1.554% larger than the smallest.

| Block | FFN width | Trainable parameters per block | Trainable parameters per model |
| --- | ---: | ---: | ---: |
| tmt0 | 128 | 16,768 | 99,585 |
| tmt1 | 128 | 17,152 | 100,353 |
| gdn | 56 | 17,026 | 100,101 |
| cms | 53 | 17,542 | 101,133 |
| titans | Native | 16,771 | 99,591 |

The encoder and decoder contribute 66,049 parameters to each total. Frozen recurrent state and Titans' fast matrices are excluded.

## A. Batched LM throughput

Each model trained for 16 updates on 4,096 next-byte targets from seed-selected 17-byte spans of `VISION.md`. Eval BPB uses the existing held-out byte passages in `tmt.runtime.benchmark.BPB_SENTENCES` with state carried across evaluation windows within each passage. Training wall time includes the synchronized optimizer updates and excludes evaluation. Values are means ± sample SD across the three seeds.

| Block | Trainable params | tok/s | Wall s | Eval BPB |
| --- | --- | --- | --- | --- |
| tmt0 | 99,585 | 6,182 ± 174 | 0.66 ± 0.02 | 4.619 ± 0.168 |
| tmt1 | 100,353 | 5,331 ± 145 | 0.77 ± 0.02 | 4.635 ± 0.174 |
| gdn | 100,101 | 4,134 ± 94 | 0.99 ± 0.02 | 4.944 ± 0.351 |
| cms | 101,133 | 4,397 ± 199 | 0.93 ± 0.04 | 4.636 ± 0.116 |
| titans | 99,591 | 827 ± 22 | 4.96 ± 0.13 | 4.521 ± 0.110 |

## B. Continual shift

A freshly seeded model warmed up for 32 updates on 16 unchanged and 16 obsolete associations in two training formats. Each arm started with the same warmup weights and optimizer state. The shift introduced 16 new associations and replaced the values of 16 existing associations. Online, Replay, and FormatControl each performed 16 updates over 4,096 target tokens, including end-of-document targets. Replay alternated equal-sized shift and prior batches, using exactly 2,048 targets from each. FormatControl replaced every shift clause with a prior unchanged clause of the same format and value.

Wake-to-Sleep processed 512 prior and 512 shift wake targets in one training format, then optimized 256 sampled episodic targets in 16 batched sleep updates. Its time covers wake and sleep, and its throughput counts both wake and optimized targets. Sleep reconstructs each episode's prefix with frozen weights. The fast residual is cleared before evaluation. The sleep comparison matches optimizer updates and has a smaller token budget.

Evaluation used a held-out query wrapper and independently reset recurrent state for each fact. Recall is accuracy across four candidate value bytes. Target-span NLL is the mean negative log-probability of the correct value byte in nats, using the full vocabulary. The unchanged BPB delta is post-shift minus pre-shift BPB on the unchanged clauses. Positive values indicate worse BPB. A reversal occurs when the correct updated byte overtakes the obsolete byte after warmup favored the obsolete byte. All 16 updated facts in every run qualified. Every model had 100% unchanged recall and 0% updated recall after warmup.

Titans' `reset-M=0` row reuses the trained Online weights. It clamps the matrix to zero at every evaluation token, including query-local writes. The row shares Online's training time, throughput, and live pre-shift reference. Means ± sample SD are across seeds.

| Block | Arm | Unchanged NLL | New NLL | Updated NLL | Unchanged recall % | New recall % | Updated recall % | Reversed % | Unchanged BPB delta | tok/s | Wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 2.784 ± 0.272 | 0.248 ± 0.211 | 0.324 ± 0.213 | 10.4 ± 3.6 | 97.9 ± 3.6 | 93.8 ± 6.2 | 95.8 ± 3.6 | 0.836 ± 1.052 | 5,525 ± 215 | 0.74 ± 0.03 |
| tmt0 | 1:1 CE Replay | 0.164 ± 0.082 | 0.614 ± 0.466 | 1.397 ± 0.400 | 100.0 ± 0.0 | 91.7 ± 7.2 | 43.8 ± 6.2 | 45.8 ± 3.6 | 0.381 ± 1.006 | 5,429 ± 227 | 0.76 ± 0.03 |
| tmt0 | FormatControl | 0.002 ± 0.001 | 8.675 ± 2.696 | 12.788 ± 2.006 | 100.0 ± 0.0 | 20.8 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.727 ± 1.104 | 5,238 ± 30 | 0.78 ± 0.00 |
| tmt0 | Wake-to-Sleep | 1.016 ± 0.501 | 5.690 ± 0.854 | 6.689 ± 1.313 | 79.2 ± 13.0 | 33.3 ± 9.5 | 14.6 ± 3.6 | 22.9 ± 9.5 | 0.867 ± 1.135 | 1,811 ± 79 | 0.71 ± 0.03 |
| tmt1 | Online | 2.454 ± 0.215 | 0.275 ± 0.250 | 0.320 ± 0.167 | 10.4 ± 3.6 | 95.8 ± 7.2 | 95.8 ± 3.6 | 95.8 ± 3.6 | 0.742 ± 0.822 | 4,770 ± 246 | 0.86 ± 0.04 |
| tmt1 | 1:1 CE Replay | 0.177 ± 0.092 | 0.511 ± 0.342 | 1.217 ± 0.358 | 100.0 ± 0.0 | 95.8 ± 3.6 | 47.9 ± 7.2 | 52.1 ± 3.6 | 0.432 ± 0.798 | 4,416 ± 238 | 0.93 ± 0.05 |
| tmt1 | FormatControl | 0.002 ± 0.002 | 8.714 ± 2.246 | 12.524 ± 0.862 | 100.0 ± 0.0 | 20.8 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.643 ± 1.059 | 4,372 ± 669 | 0.95 ± 0.14 |
| tmt1 | Wake-to-Sleep | 0.883 ± 0.338 | 5.354 ± 1.287 | 6.520 ± 1.666 | 79.2 ± 3.6 | 33.3 ± 7.2 | 22.9 ± 13.0 | 22.9 ± 13.0 | 0.749 ± 1.354 | 1,676 ± 31 | 0.76 ± 0.01 |
| gdn | Online | 3.594 ± 1.317 | 0.609 ± 0.523 | 0.777 ± 0.823 | 31.2 ± 22.5 | 81.2 ± 16.5 | 93.8 ± 6.2 | 93.8 ± 6.2 | 0.848 ± 1.108 | 3,766 ± 481 | 1.10 ± 0.15 |
| gdn | 1:1 CE Replay | 0.892 ± 1.131 | 1.846 ± 1.657 | 2.167 ± 1.417 | 83.3 ± 13.0 | 68.8 ± 16.5 | 39.6 ± 32.1 | 39.6 ± 32.1 | 0.072 ± 0.129 | 3,679 ± 629 | 1.14 ± 0.21 |
| gdn | FormatControl | 0.020 ± 0.029 | 14.280 ± 4.449 | 14.462 ± 2.544 | 100.0 ± 0.0 | 29.2 ± 7.2 | 6.2 ± 6.2 | 6.2 ± 6.2 | -0.525 ± 0.759 | 3,319 ± 309 | 1.24 ± 0.11 |
| cms | Online | 2.862 ± 0.261 | 0.335 ± 0.242 | 0.602 ± 0.380 | 37.5 ± 21.7 | 97.9 ± 3.6 | 83.3 ± 13.0 | 83.3 ± 13.0 | 0.689 ± 0.139 | 3,975 ± 260 | 1.03 ± 0.07 |
| cms | 1:1 CE Replay | 0.428 ± 0.386 | 0.621 ± 0.363 | 1.448 ± 0.523 | 95.8 ± 3.6 | 85.4 ± 13.0 | 37.5 ± 16.5 | 37.5 ± 16.5 | 0.948 ± 1.772 | 3,795 ± 619 | 1.10 ± 0.19 |
| cms | FormatControl | 0.021 ± 0.027 | 4.062 ± 0.776 | 13.507 ± 7.300 | 100.0 ± 0.0 | 37.5 ± 18.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | -0.231 ± 0.301 | 3,920 ± 367 | 1.05 ± 0.10 |
| titans | Online | 0.411 ± 0.034 | 0.967 ± 0.558 | 1.489 ± 0.319 | 100.0 ± 0.0 | 89.6 ± 3.6 | 79.2 ± 3.6 | 79.2 ± 3.6 | 0.326 ± 0.126 | 833 ± 32 | 4.92 ± 0.20 |
| titans | Online / reset-M=0 | 0.612 ± 0.077 | 1.452 ± 0.461 | 1.811 ± 0.441 | 100.0 ± 0.0 | 95.8 ± 7.2 | 75.0 ± 0.0 | 75.0 ± 0.0 | 0.987 ± 0.164 | 833 ± 32 | 4.92 ± 0.20 |
| titans | 1:1 CE Replay | 0.332 ± 0.020 | 1.460 ± 0.750 | 2.802 ± 0.339 | 100.0 ± 0.0 | 81.2 ± 10.8 | 6.2 ± 10.8 | 6.2 ± 10.8 | 0.186 ± 0.067 | 838 ± 25 | 4.89 ± 0.14 |
| titans | FormatControl | 0.188 ± 0.029 | 6.153 ± 1.132 | 11.576 ± 0.857 | 100.0 ± 0.0 | 29.2 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.035 ± 0.065 | 807 ± 55 | 5.09 ± 0.34 |

Replay delivered 83.3–100% unchanged recall and lowered updated recall relative to Online for all five blocks. Titans Online retained 100% unchanged recall and the live matrix reduced target-span NLL across all three cohorts, while new-fact four-choice recall was 6.25 percentage points higher with the matrix clamped. Both Wake-to-Sleep arms reached 79.2% unchanged recall and 33.3% new recall at the stated wake and sleep budgets.

## Reproduce

Use the installed MLX CPU environment and the repository root. Add `--json` with an output path to save the per-seed metrics, training budgets, and aggregates.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/benchmark_scaled_archs.py
```
