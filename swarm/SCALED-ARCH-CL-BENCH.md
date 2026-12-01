# Scaled matched-parameter architecture and continual learning benchmark

The three-seed run used seeds 11, 22, and 33 with Python 3.14.4 and MLX CPU 0.32.5 on a shared CPU host. It finished in 342.14 seconds, including the token-matched Wake-to-Sleep arm. The full suite passed 217 tests in 149.14 seconds. Timings are noisy because the host was shared, so compare throughput within a run, not across runs. The run used the existing runtime and made zero LLM API calls.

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
| tmt0 | 99,585 | 4,181 ± 1,530 | 1.06 ± 0.32 | 4.619 ± 0.168 |
| tmt1 | 100,353 | 3,507 ± 1,316 | 1.27 ± 0.39 | 4.635 ± 0.174 |
| gdn | 100,101 | 2,618 ± 982 | 1.70 ± 0.53 | 4.944 ± 0.351 |
| cms | 101,133 | 2,837 ± 1,316 | 1.63 ± 0.60 | 4.636 ± 0.116 |
| titans | 99,591 | 476 ± 33 | 8.63 ± 0.60 | 4.521 ± 0.110 |

## B. Continual shift

A freshly seeded model warmed up for 32 updates on 16 unchanged and 16 obsolete associations in two training formats. Each arm started with the same warmup weights and optimizer state. The shift introduced 16 new associations and replaced the values of 16 existing associations. Online, Replay, and FormatControl each performed 16 updates over 4,096 target tokens, including end-of-document targets. Replay alternated equal-sized shift and prior batches, using exactly 2,048 targets from each. FormatControl replaced every shift clause with a prior unchanged clause of the same format and value.

Wake-to-Sleep is reported twice because its optimizer budget does not line up with the other arms on both axes at once. Both rows process 512 prior and 512 shift wake targets in one training format, then run batched sleep updates on sampled episodic targets (16 targets per update). The step-matched row runs 16 sleep updates and so optimizes 256 targets, 16x fewer than the 4,096 targets Online optimizes. The token-matched row runs 256 sleep updates and so optimizes 4,096 targets, equal to Online, but takes 16x as many optimizer updates. Neither row is equal in total compute: wake adds 1,024 targets to each, and the `Opt updates` and `Opt tokens` columns show each arm's optimizer budget. Time covers wake and sleep, and throughput counts wake and optimized targets. Sleep reconstructs each episode's prefix with frozen weights. The fast residual is cleared before evaluation. Compare Wake-to-Sleep against Online only on the token-matched row; the step-matched row is a smaller-budget variant.

Evaluation used a held-out query wrapper and independently reset recurrent state for each fact. Recall is accuracy across four candidate value bytes. Target-span NLL is the mean negative log-probability of the correct value byte in nats, using the full vocabulary. The unchanged BPB delta is post-shift minus pre-shift BPB on the unchanged clauses. Positive values indicate worse BPB. A reversal occurs when the correct updated byte overtakes the obsolete byte after warmup favored the obsolete byte. All 16 updated facts in every run qualified. Every model had 100% unchanged recall and 0% updated recall after warmup.

Titans' `reset-M=0` row reuses the trained Online weights. It clamps the matrix to zero at every evaluation token, including query-local writes. The row shares Online's training time and throughput. Its unchanged BPB delta is measured against a pre-shift reference with the same warmup weights and the matrix clamped, so clamping is not counted as forgetting. Against Online's live pre-shift reference the same row's delta is 0.987 ± 0.164; the per-seed JSON stores it as `forgetting_delta_live_ref`. Means ± sample SD are across seeds.

| Block | Arm | Unchanged NLL | New NLL | Updated NLL | Unchanged recall % | New recall % | Updated recall % | Reversed % | Unchanged BPB delta | Opt updates | Opt tokens | tok/s | Wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 2.784 ± 0.272 | 0.248 ± 0.211 | 0.324 ± 0.213 | 10.4 ± 3.6 | 97.9 ± 3.6 | 93.8 ± 6.2 | 95.8 ± 3.6 | 0.836 ± 1.052 | 16 ± 0 | 4,096 ± 0 | 3,817 ± 1,018 | 1.12 ± 0.26 |
| tmt0 | 1:1 CE Replay | 0.164 ± 0.082 | 0.614 ± 0.466 | 1.397 ± 0.400 | 100.0 ± 0.0 | 91.7 ± 7.2 | 43.8 ± 6.2 | 45.8 ± 3.6 | 0.381 ± 1.006 | 16 ± 0 | 4,096 ± 0 | 3,795 ± 1,179 | 1.14 ± 0.30 |
| tmt0 | FormatControl | 0.002 ± 0.001 | 8.675 ± 2.696 | 12.788 ± 2.006 | 100.0 ± 0.0 | 20.8 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.727 ± 1.104 | 16 ± 0 | 4,096 ± 0 | 3,715 ± 1,286 | 1.18 ± 0.34 |
| tmt0 | Wake-to-Sleep (step-matched) | 1.016 ± 0.501 | 5.690 ± 0.854 | 6.689 ± 1.313 | 79.2 ± 13.0 | 33.3 ± 9.5 | 14.6 ± 3.6 | 22.9 ± 9.5 | 0.867 ± 1.135 | 16 ± 0 | 256 ± 0 | 1,245 ± 456 | 1.11 ± 0.35 |
| tmt0 | Wake-to-Sleep (token-matched) | 0.021 ± 0.008 | 1.169 ± 0.194 | 2.109 ± 0.235 | 100.0 ± 0.0 | 89.6 ± 13.0 | 6.2 ± 10.8 | 6.2 ± 10.8 | -0.584 ± 0.757 | 256 ± 0 | 4,096 ± 0 | 643 ± 225 | 8.55 ± 2.50 |
| tmt1 | Online | 2.454 ± 0.215 | 0.275 ± 0.250 | 0.320 ± 0.167 | 10.4 ± 3.6 | 95.8 ± 7.2 | 95.8 ± 3.6 | 95.8 ± 3.6 | 0.742 ± 0.822 | 16 ± 0 | 4,096 ± 0 | 3,092 ± 1,030 | 1.41 ± 0.39 |
| tmt1 | 1:1 CE Replay | 0.177 ± 0.092 | 0.511 ± 0.342 | 1.217 ± 0.358 | 100.0 ± 0.0 | 95.8 ± 3.6 | 47.9 ± 7.2 | 52.1 ± 3.6 | 0.432 ± 0.798 | 16 ± 0 | 4,096 ± 0 | 3,001 ± 867 | 1.43 ± 0.36 |
| tmt1 | FormatControl | 0.002 ± 0.002 | 8.714 ± 2.246 | 12.524 ± 0.862 | 100.0 ± 0.0 | 20.8 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.643 ± 1.059 | 16 ± 0 | 4,096 ± 0 | 2,905 ± 958 | 1.51 ± 0.44 |
| tmt1 | Wake-to-Sleep (step-matched) | 0.883 ± 0.338 | 5.354 ± 1.287 | 6.520 ± 1.666 | 79.2 ± 3.6 | 33.3 ± 7.2 | 22.9 ± 13.0 | 22.9 ± 13.0 | 0.749 ± 1.354 | 16 ± 0 | 256 ± 0 | 1,016 ± 509 | 1.48 ± 0.70 |
| tmt1 | Wake-to-Sleep (token-matched) | 0.025 ± 0.008 | 1.393 ± 0.111 | 2.107 ± 0.486 | 100.0 ± 0.0 | 87.5 ± 6.2 | 8.3 ± 7.2 | 8.3 ± 7.2 | -1.673 ± 1.503 | 256 ± 0 | 4,096 ± 0 | 531 ± 228 | 10.74 ± 3.87 |
| gdn | Online | 3.594 ± 1.317 | 0.609 ± 0.523 | 0.777 ± 0.823 | 31.2 ± 22.5 | 81.2 ± 16.5 | 93.8 ± 6.2 | 93.8 ± 6.2 | 0.848 ± 1.108 | 16 ± 0 | 4,096 ± 0 | 2,599 ± 1,047 | 1.73 ± 0.58 |
| gdn | 1:1 CE Replay | 0.892 ± 1.131 | 1.846 ± 1.657 | 2.167 ± 1.417 | 83.3 ± 13.0 | 68.8 ± 16.5 | 39.6 ± 32.1 | 39.6 ± 32.1 | 0.072 ± 0.129 | 16 ± 0 | 4,096 ± 0 | 2,538 ± 1,049 | 1.79 ± 0.63 |
| gdn | FormatControl | 0.020 ± 0.029 | 14.280 ± 4.449 | 14.462 ± 2.544 | 100.0 ± 0.0 | 29.2 ± 7.2 | 6.2 ± 6.2 | 6.2 ± 6.2 | -0.525 ± 0.759 | 16 ± 0 | 4,096 ± 0 | 2,243 ± 675 | 1.93 ± 0.50 |
| cms | Online | 2.862 ± 0.261 | 0.335 ± 0.242 | 0.602 ± 0.380 | 37.5 ± 21.7 | 97.9 ± 3.6 | 83.3 ± 13.0 | 83.3 ± 13.0 | 0.689 ± 0.139 | 16 ± 0 | 4,096 ± 0 | 2,557 ± 978 | 1.74 ± 0.55 |
| cms | 1:1 CE Replay | 0.428 ± 0.386 | 0.621 ± 0.363 | 1.448 ± 0.523 | 95.8 ± 3.6 | 85.4 ± 13.0 | 37.5 ± 16.5 | 37.5 ± 16.5 | 0.948 ± 1.772 | 16 ± 0 | 4,096 ± 0 | 2,041 ± 420 | 2.06 ± 0.39 |
| cms | FormatControl | 0.021 ± 0.027 | 4.062 ± 0.776 | 13.507 ± 7.300 | 100.0 ± 0.0 | 37.5 ± 18.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | -0.231 ± 0.301 | 16 ± 0 | 4,096 ± 0 | 2,141 ± 294 | 1.94 ± 0.26 |
| titans | Online | 0.411 ± 0.034 | 0.967 ± 0.558 | 1.489 ± 0.319 | 100.0 ± 0.0 | 89.6 ± 3.6 | 79.2 ± 3.6 | 79.2 ± 3.6 | 0.326 ± 0.126 | 16 ± 0 | 4,096 ± 0 | 492 ± 27 | 8.35 ± 0.45 |
| titans | Online / reset-M=0 | 0.612 ± 0.077 | 1.452 ± 0.461 | 1.811 ± 0.441 | 100.0 ± 0.0 | 95.8 ± 7.2 | 75.0 ± 0.0 | 75.0 ± 0.0 | 0.602 ± 0.149 | 16 ± 0 | 4,096 ± 0 | 492 ± 27 | 8.35 ± 0.45 |
| titans | 1:1 CE Replay | 0.332 ± 0.020 | 1.460 ± 0.750 | 2.802 ± 0.339 | 100.0 ± 0.0 | 81.2 ± 10.8 | 6.2 ± 10.8 | 6.2 ± 10.8 | 0.186 ± 0.067 | 16 ± 0 | 4,096 ± 0 | 490 ± 14 | 8.36 ± 0.23 |
| titans | FormatControl | 0.188 ± 0.029 | 6.153 ± 1.132 | 11.576 ± 0.857 | 100.0 ± 0.0 | 29.2 ± 3.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.035 ± 0.065 | 16 ± 0 | 4,096 ± 0 | 487 ± 3 | 8.41 ± 0.05 |

Replay delivered 83.3–100% unchanged recall and lowered updated recall relative to Online for all five blocks. Titans Online retained 100% unchanged recall and the live matrix reduced target-span NLL across all three cohorts, while new-fact four-choice recall was 6.25 percentage points higher with the matrix clamped. At matched optimizer updates, Wake-to-Sleep reached 79.2% unchanged recall and 33.3% new recall. At matched optimized tokens, it reached 100% unchanged recall and 87.5–89.6% new recall, but only 6.2–8.3% updated recall, against 93.8–95.8% for Online. The token-matched rows take 256 optimizer updates, so they trade 16x the updates for the token match.

## Reproduce

Use an environment with MLX and `PYTHONPATH=./src` (or install the package) so `tmt` imports from a source checkout. Add `--json` with an output path to save the per-seed metrics, training budgets, and aggregates.

```bash
PYTHONPATH=./src python -m pytest -q
PYTHONPATH=./src python scripts/benchmark_scaled_archs.py
```
