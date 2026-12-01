# Modular adaptation and eight-byte TBPTT at dim 128

The two-layer, byte-token models use the matched FFN widths from the [scaled architecture benchmark](SCALED-ARCH-CL-BENCH.md) at `282222f`. All five base blocks have about 100,000 trainable parameters. The modular arm adds 3,080 parameters through a rank-eight decoder residual. The experiment uses local MLX and synthetic byte sequences.

## Recurrent probes

Each seed and probe trains a separate model. Tracking episodes write two, four, or eight distinct keys twice in independently sampled orders, then query one key for its latest value. Every second write changes the value. Recall episodes write two key-value pairs, insert exactly six or sixteen independently sampled distractor bytes, then query either key. Both tasks draw values from eight choices, so uniform guessing gives 12.5% expected accuracy.

Each arm receives the same sequence of 16-lane, eight-byte windows. Fixed prefix bytes align answers at window ends. State resets at episode starts and carries forward between windows. TMT0 Online uses its usual eligibility traces. TBPTT uses exact gradients within each window and treats the incoming recurrent state as constant. The other blocks use their existing gradient rules. The adapter arm shares the first 60 TMT0 updates and freezes those weights for the final 60 while AdamW trains only the residual.

Set `tbptt_window` and `seq_len` to `8` in a TMT0 model config to use this gradient rule through `train_window`. To adapt a frozen model independently, construct a `DecoderAdapter` and apply it to the base features and logits. Omitting the residual gives the base prediction.

Each probe spends 120 updates and 15,360 optimized targets per arm, including prefix and distractor targets. Each query answer receives eight times the weight of a regular next-byte target. Longer prompts fit fewer answer targets in the same budget. Each evaluation uses 256 fresh, unique prompts from a separate random stream with exact training-prompt collisions excluded. Probe evaluation passes only the prompt into the model. Each cell gives eight-choice accuracy in percent, followed by full-vocabulary answer NLL in nats.

## Continual learning shift

Each arm starts from the same TMT0 warmup, which trains for 32 updates and 8,192 targets on unchanged and obsolete associations. Shift training introduces new associations and replaces obsolete values. Evaluation uses a distinct query wrapper, resets state for each association, and scores the answer from logits before the answer byte enters the model. Four-choice recall and full-vocabulary answer NLL are reported for unchanged, new, and updated associations. Reversal measures how often an updated value overtakes the obsolete value among keys that favored the obsolete value before the shift.

All shift arms spend 16 updates and 4,096 optimized targets. CE Replay uses 2,048 shift targets and 2,048 prior targets. Wake-to-Sleep batches 256 terminal targets per sleep step, reconstructing prefixes with frozen weights and adding 1,024 wake targets outside the optimizer budget. The adapter uses the same shift stream as Online. Its base weights and optimizer step stay frozen. The detached row evaluates the same base after removing the residual and reports the same training budget as the attached row.

Positive unchanged BPB delta indicates forgetting. The detached row must match the warmup scores and updated-value margins exactly, and the benchmark checks that the base weights and optimizer step are unchanged. Detaching also removes the adapter's acquired associations.

## Reproduce

From the repository root in an environment with MLX and pytest available, run the following commands. The JSON option records per-seed metrics and phase budgets.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python scripts/benchmark_modular_matrix.py --json modular-matrix.json
```

The full suite covered the fixed-boundary finite-difference gradient, exact adapter detach invariance, matched optimizer budgets, disjoint probe prompts, and rejection of non-finite losses.

```text
........................................................................ [ 30%]
........................................................................ [ 61%]
........................................................................ [ 92%]
................                                                        [100%]
233 passed in 131.90s (0:02:11)
```

## Results

Titans gave the clearest delayed-recall gain. At 16 bytes it reached 23.5% mean accuracy against 14.2% for online TMT0 and improved in four of five seeds. At six bytes, TMT0 led with 52.7%. TBPTT improved two-item tracking by 1.41 percentage points in the mean and in four of five seeds, then lost 31.48 percentage points on six-byte recall. CMS led eight-item tracking at 15.5%, close to the 12.5% guessing rate. The full matrix spans 99,585 to 102,665 parameters.

The table reports mean accuracy changes from online TMT0 in percentage points, with the number of seeds that improved in parentheses.

| Arm | Track 2 | Track 4 | Track 8 | Recall 6b | Recall 16b |
| --- | --- | --- | --- | --- | --- |
| TMT1 | +0.23 (4/5) | -1.56 (0/5) | -0.23 (2/5) | -0.63 (2/5) | +0.86 (4/5) |
| GDN | -14.22 (0/5) | -3.20 (0/5) | -1.64 (2/5) | -38.44 (0/5) | +0.47 (3/5) |
| CMS | -9.14 (0/5) | -3.52 (2/5) | +1.64 (3/5) | -37.73 (0/5) | -0.16 (3/5) |
| Titans | -30.39 (0/5) | -6.88 (0/5) | -1.33 (2/5) | -37.11 (0/5) | +9.30 (4/5) |
| TMT0 + TBPTT | +1.41 (4/5) | +0.08 (2/5) | +0.78 (3/5) | -31.48 (0/5) | -0.39 (1/5) |
| TMT0 + Modular Adapter | -4.30 (0/5) | -4.06 (1/5) | -0.63 (1/5) | -5.55 (1/5) | +0.63 (3/5) |

Detaching the adapter recovered the warmup exactly in all five seeds, with `0.0` unchanged BPB delta and 100% unchanged recall. With the adapter attached, updated recall averaged 56.25% and unchanged recall averaged 25%. CE Replay also reached 56.25% updated recall and retained 100% unchanged recall. Wake-to-Sleep retained 100% unchanged recall and averaged 0% updated recall at the matched budget. Whole-clause BPB and value recall measure different behavior, as the Online results show.

| Shift arm | Mean unchanged BPB delta | Unchanged recall % | New recall % | Updated recall % |
| --- | --- | --- | --- | --- |
| Online | +0.076 | 16.25 | 98.75 | 96.25 |
| 1:1 CE Replay | -0.194 | 100.00 | 90.00 | 56.25 |
| Wake-to-Sleep (token-matched) | -0.253 | 100.00 | 86.25 | 0.00 |
| tmt0 + Modular Adapter | -0.145 | 25.00 | 26.25 | 56.25 |
| Modular Adapter detached | 0.000 | 100.00 | 26.25 | 0.00 |

## Full five-seed tables

### Track 2

| Arm | Parameters | Opt updates | Opt tokens | Answers | 11 | 22 | 33 | 44 | 55 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 99585 | 120 | 15360 | 960 | 50.0 / 1.399 | 51.2 / 1.327 | 45.7 / 1.380 | 51.2 / 1.315 | 48.0 / 1.495 | 49.2 / 1.383 |
| tmt1 | 100353 | 120 | 15360 | 960 | 46.5 / 1.415 | 52.0 / 1.324 | 48.8 / 1.390 | 51.6 / 1.332 | 48.4 / 1.511 | 49.5 / 1.394 |
| gdn | 100101 | 120 | 15360 | 960 | 39.8 / 1.783 | 19.5 / 2.071 | 37.5 / 1.768 | 38.3 / 1.766 | 39.8 / 1.753 | 35.0 / 1.828 |
| cms | 101133 | 120 | 15360 | 960 | 43.4 / 1.612 | 44.1 / 1.605 | 37.9 / 1.642 | 41.0 / 1.564 | 34.0 / 1.695 | 40.1 / 1.623 |
| titans | 99591 | 120 | 15360 | 960 | 13.3 / 2.093 | 23.0 / 2.043 | 18.8 / 2.065 | 16.8 / 2.046 | 22.3 / 2.062 | 18.8 / 2.062 |
| tmt0 + TBPTT (K=8) | 99585 | 120 | 15360 | 960 | 48.8 / 1.381 | 55.5 / 1.219 | 47.7 / 1.318 | 52.3 / 1.267 | 48.8 / 1.457 | 50.6 / 1.328 |
| tmt0 + Modular Adapter | 102665 | 120 | 15360 | 960 | 45.7 / 1.465 | 43.8 / 1.561 | 43.4 / 1.654 | 47.7 / 1.459 | 44.1 / 1.564 | 44.9 / 1.541 |

### Track 4

| Arm | Parameters | Opt updates | Opt tokens | Answers | 11 | 22 | 33 | 44 | 55 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 99585 | 120 | 15360 | 640 | 19.9 / 2.099 | 15.6 / 2.169 | 17.6 / 2.034 | 23.4 / 1.951 | 21.9 / 2.016 | 19.7 / 2.054 |
| tmt1 | 100353 | 120 | 15360 | 640 | 19.9 / 2.065 | 14.5 / 2.153 | 17.6 / 2.053 | 19.9 / 1.953 | 18.8 / 2.046 | 18.1 / 2.054 |
| gdn | 100101 | 120 | 15360 | 640 | 16.4 / 2.185 | 10.5 / 2.186 | 16.0 / 2.076 | 21.9 / 2.049 | 17.6 / 2.096 | 16.5 / 2.118 |
| cms | 101133 | 120 | 15360 | 640 | 14.1 / 2.122 | 18.4 / 2.129 | 20.3 / 1.987 | 12.5 / 2.143 | 15.6 / 2.095 | 16.2 / 2.095 |
| titans | 99591 | 120 | 15360 | 640 | 13.7 / 2.168 | 10.5 / 2.169 | 16.0 / 2.084 | 11.7 / 2.150 | 12.1 / 2.101 | 12.8 / 2.135 |
| tmt0 + TBPTT (K=8) | 99585 | 120 | 15360 | 640 | 19.5 / 2.102 | 15.2 / 2.113 | 18.8 / 2.009 | 23.8 / 1.942 | 21.5 / 2.001 | 19.8 / 2.033 |
| tmt0 + Modular Adapter | 102665 | 120 | 15360 | 640 | 13.7 / 2.115 | 12.1 / 2.120 | 18.0 / 2.032 | 20.3 / 2.039 | 14.1 / 2.073 | 15.6 / 2.076 |

### Track 8

| Arm | Parameters | Opt updates | Opt tokens | Answers | 11 | 22 | 33 | 44 | 55 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 99585 | 120 | 15360 | 384 | 12.5 / 2.147 | 12.9 / 2.093 | 14.8 / 2.142 | 16.4 / 2.089 | 12.5 / 2.100 | 13.8 / 2.114 |
| tmt1 | 100353 | 120 | 15360 | 384 | 10.5 / 2.186 | 15.6 / 2.097 | 14.1 / 2.135 | 12.9 / 2.116 | 14.8 / 2.098 | 13.6 / 2.126 |
| gdn | 100101 | 120 | 15360 | 384 | 10.9 / 2.170 | 14.8 / 2.128 | 13.3 / 2.119 | 9.0 / 2.171 | 12.9 / 2.123 | 12.2 / 2.142 |
| cms | 101133 | 120 | 15360 | 384 | 16.4 / 2.158 | 17.6 / 2.127 | 14.8 / 2.132 | 14.1 / 2.110 | 14.5 / 2.138 | 15.5 / 2.133 |
| titans | 99591 | 120 | 15360 | 384 | 16.0 / 2.153 | 14.1 / 2.106 | 13.3 / 2.141 | 7.8 / 2.114 | 11.3 / 2.111 | 12.5 / 2.125 |
| tmt0 + TBPTT (K=8) | 99585 | 120 | 15360 | 384 | 12.1 / 2.160 | 13.3 / 2.091 | 16.4 / 2.115 | 15.6 / 2.096 | 15.6 / 2.087 | 14.6 / 2.110 |
| tmt0 + Modular Adapter | 102665 | 120 | 15360 | 384 | 12.5 / 2.075 | 12.9 / 2.122 | 14.1 / 2.091 | 12.9 / 2.106 | 13.7 / 2.116 | 13.2 / 2.102 |

### Recall 6b

| Arm | Parameters | Opt updates | Opt tokens | Answers | 11 | 22 | 33 | 44 | 55 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 99585 | 120 | 15360 | 960 | 56.2 / 1.152 | 51.2 / 1.242 | 45.3 / 1.412 | 55.5 / 1.101 | 55.1 / 1.119 | 52.7 / 1.205 |
| tmt1 | 100353 | 120 | 15360 | 960 | 55.1 / 1.184 | 49.6 / 1.282 | 45.7 / 1.362 | 56.2 / 1.148 | 53.5 / 1.124 | 52.0 / 1.220 |
| gdn | 100101 | 120 | 15360 | 960 | 14.1 / 2.250 | 17.6 / 2.081 | 12.1 / 2.266 | 13.7 / 2.119 | 13.7 / 2.116 | 14.2 / 2.166 |
| cms | 101133 | 120 | 15360 | 960 | 16.4 / 2.145 | 16.4 / 2.028 | 13.3 / 2.293 | 16.8 / 2.098 | 11.7 / 2.156 | 14.9 / 2.144 |
| titans | 99591 | 120 | 15360 | 960 | 15.2 / 2.097 | 17.2 / 2.105 | 16.4 / 2.139 | 14.8 / 2.085 | 14.1 / 2.136 | 15.5 / 2.112 |
| tmt0 + TBPTT (K=8) | 99585 | 120 | 15360 | 960 | 27.0 / 1.985 | 19.9 / 2.030 | 18.0 / 2.227 | 20.7 / 1.985 | 20.3 / 2.139 | 21.2 / 2.073 |
| tmt0 + Modular Adapter | 102665 | 120 | 15360 | 960 | 45.3 / 1.382 | 44.5 / 1.598 | 46.1 / 1.381 | 50.0 / 1.663 | 49.6 / 1.397 | 47.1 / 1.484 |

### Recall 16b

| Arm | Parameters | Opt updates | Opt tokens | Answers | 11 | 22 | 33 | 44 | 55 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 99585 | 120 | 15360 | 640 | 14.8 / 2.222 | 13.3 / 2.197 | 14.1 / 2.187 | 16.0 / 2.114 | 12.9 / 2.179 | 14.2 / 2.180 |
| tmt1 | 100353 | 120 | 15360 | 640 | 12.5 / 2.198 | 15.2 / 2.221 | 15.6 / 2.165 | 17.6 / 2.099 | 14.5 / 2.197 | 15.1 / 2.176 |
| gdn | 100101 | 120 | 15360 | 640 | 13.3 / 2.282 | 14.5 / 2.309 | 17.2 / 2.204 | 13.7 / 2.160 | 14.8 / 2.221 | 14.7 / 2.235 |
| cms | 101133 | 120 | 15360 | 640 | 15.6 / 2.197 | 14.1 / 2.268 | 15.6 / 2.143 | 15.2 / 2.122 | 9.8 / 2.282 | 14.1 / 2.202 |
| titans | 99591 | 120 | 15360 | 640 | 14.5 / 2.216 | 23.4 / 1.957 | 19.1 / 2.041 | 27.3 / 1.996 | 33.2 / 1.980 | 23.5 / 2.038 |
| tmt0 + TBPTT (K=8) | 99585 | 120 | 15360 | 640 | 13.3 / 2.286 | 12.1 / 2.263 | 13.7 / 2.148 | 15.6 / 2.150 | 14.5 / 2.227 | 13.8 / 2.215 |
| tmt0 + Modular Adapter | 102665 | 120 | 15360 | 640 | 18.0 / 2.124 | 14.8 / 2.217 | 14.1 / 2.124 | 12.9 / 2.129 | 14.5 / 2.178 | 14.8 / 2.154 |

### Online

| Seed | Opt updates | Opt tokens | Wake tokens | Unchanged BPB delta | unchanged | new | updated | Reversal % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 4096 | 0 | 1.515 | 12.5 / 2.519 | 100.0 / 0.093 | 93.8 / 0.386 | 93.8 |
| 22 | 16 | 4096 | 0 | -0.377 | 6.2 / 3.062 | 93.8 / 0.489 | 100.0 / 0.087 | 100.0 |
| 33 | 16 | 4096 | 0 | 1.369 | 12.5 / 2.770 | 100.0 / 0.162 | 87.5 / 0.500 | 93.8 |
| 44 | 16 | 4096 | 0 | 0.758 | 25.0 / 2.110 | 100.0 / 0.263 | 100.0 / 0.372 | 100.0 |
| 55 | 16 | 4096 | 0 | -2.886 | 25.0 / 2.903 | 100.0 / 0.370 | 100.0 / 0.257 | 100.0 |

### 1:1 CE Replay

| Seed | Opt updates | Opt tokens | Wake tokens | Unchanged BPB delta | unchanged | new | updated | Reversal % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 4096 | 0 | 0.918 | 100.0 / 0.155 | 87.5 / 0.442 | 43.8 / 1.384 | 43.8 |
| 22 | 16 | 4096 | 0 | -0.780 | 100.0 / 0.250 | 87.5 / 1.141 | 50.0 / 1.003 | 50.0 |
| 33 | 16 | 4096 | 0 | 1.005 | 100.0 / 0.086 | 100.0 / 0.259 | 37.5 / 1.804 | 43.8 |
| 44 | 16 | 4096 | 0 | 0.330 | 100.0 / 0.256 | 75.0 / 0.634 | 68.8 / 0.841 | 68.8 |
| 55 | 16 | 4096 | 0 | -2.441 | 100.0 / 0.149 | 100.0 / 0.562 | 81.2 / 0.833 | 81.2 |

### Wake-to-Sleep (token-matched)

| Seed | Opt updates | Opt tokens | Wake tokens | Unchanged BPB delta | unchanged | new | updated | Reversal % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 4096 | 1024 | 0.722 | 100.0 / 0.040 | 87.5 / 0.794 | 0.0 / 2.821 | 0.0 |
| 22 | 16 | 4096 | 1024 | -0.243 | 100.0 / 0.072 | 81.2 / 1.833 | 0.0 / 3.840 | 0.0 |
| 33 | 16 | 4096 | 1024 | 0.927 | 100.0 / 0.016 | 87.5 / 0.754 | 0.0 / 3.393 | 0.0 |
| 44 | 16 | 4096 | 1024 | 0.545 | 100.0 / 0.049 | 93.8 / 1.075 | 0.0 / 2.934 | 0.0 |
| 55 | 16 | 4096 | 1024 | -3.217 | 100.0 / 0.014 | 81.2 / 1.868 | 0.0 / 4.153 | 0.0 |

### tmt0 + Modular Adapter

| Seed | Opt updates | Opt tokens | Wake tokens | Unchanged BPB delta | unchanged | new | updated | Reversal % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 4096 | 0 | 0.209 | 37.5 / 6.364 | 18.8 / 2.349 | 62.5 / 1.670 | 75.0 |
| 22 | 16 | 4096 | 0 | 2.472 | 31.2 / 4.089 | 18.8 / 4.369 | 68.8 / 1.791 | 75.0 |
| 33 | 16 | 4096 | 0 | -3.217 | 6.2 / 4.879 | 31.2 / 2.444 | 68.8 / 1.813 | 81.2 |
| 44 | 16 | 4096 | 0 | 0.670 | 18.8 / 7.702 | 37.5 / 3.972 | 31.2 / 2.553 | 68.8 |
| 55 | 16 | 4096 | 0 | -0.861 | 31.2 / 4.376 | 25.0 / 3.907 | 50.0 / 3.384 | 68.8 |

### Modular Adapter detached

| Seed | Opt updates | Opt tokens | Wake tokens | Unchanged BPB delta | unchanged | new | updated | Reversal % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 16 | 4096 | 0 | 0.000 | 100.0 / 0.006 | 18.8 / 4.011 | 0.0 / 10.179 | 0.0 |
| 22 | 16 | 4096 | 0 | 0.000 | 100.0 / 0.005 | 18.8 / 8.956 | 0.0 / 13.225 | 0.0 |
| 33 | 16 | 4096 | 0 | 0.000 | 100.0 / 0.017 | 31.2 / 4.155 | 0.0 / 9.415 | 0.0 |
| 44 | 16 | 4096 | 0 | 0.000 | 100.0 / 0.003 | 31.2 / 6.138 | 0.0 / 17.989 | 0.0 |
| 55 | 16 | 4096 | 0 | 0.000 | 100.0 / 0.005 | 31.2 / 8.487 | 0.0 / 18.368 | 0.0 |
