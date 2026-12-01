# Four-layer Metal continual-learning matrix

The runner requires MLX on an Apple Silicon Metal GPU and refuses to run on CPU. It uses the existing byte-token corpus, architecture implementations, optimizer, and evaluation in `tmt.runtime.scaled_archs`. All runs use seeds 11, 22, 33, 44, and 55, four layers, spread 16, batch 16, window 16, `ceonly` loss, learning rate 0.003, 16 LM updates, 32 warmup updates and 16 shift updates. The fixed feed-forward widths for tmt0, tmt1, gdn, cms and titans are 191, 190, 182, 177, 126 at `dim=128` and 384, 382, 375, 370, 255 at `dim=256`. The rank-8 adapter adds trainable parameters, and the runner checks that all six configurations remain within 5% of one another.

The same independently seeded warmup checkpoint initializes each method. Online uses shift examples. 1:1 CE Replay alternates shift and prior batches. Plain LwF adds unit-weight KL from the frozen warmup model on shift inputs. Selective LwF applies that KL only where the teacher's highest-probability vocabulary token agrees with the observed target. The shift CE remains active everywhere. The hybrid retains six of 64 prior documents (9.375%). Alternating one and two lanes per batch replay them, with selective LwF on the remaining lanes. LwF uses no prior-document buffer. Wake-to-Sleep uses the existing fast decoder, wakes on 32 prior and 32 shift documents, and samples uniformly from all captured token episodes. Each sleep update minimizes the sum of KLs to the arrival and post-update teacher distributions. The adapter variant freezes the base during all six methods and trains the rank-8 residual. Each method checks that removing it returns exactly the warmup model's held-out logits and weights.

Evaluation uses 16 facts each for unchanged, new, and updated cohorts. It queries with `Rave code ->`, a held-out wrapper formed by changing the first character of the training wrapper `Save code ->` from `S` to `R`. This is a single-character format probe. Recall is four-choice accuracy. The conditional revision rate is the fraction of updated facts where the correct value overtakes the obsolete value among those for which the obsolete value was preferred before the shift. The output stores per-seed values, so means and sample standard deviations can be computed without discarding undefined revision rates.

Memory accounting separates the frozen anchor parameter payload and prior-buffer payload. Document replay counts each retained byte token at 1 byte, including all 64 prior documents for 1:1 CE Replay and six for the hybrid. Wake-to-Sleep counts each episode context token and target at 4 bytes using an int32 encoding estimate, plus two fp16 vocabulary logit arrays at 2 bytes per element. The episode contexts are stored in Python tuples. Both buffer columns describe the logical payload of the retained records, excluding Python object overhead, temporary tensors, the shared corpus and model/optimizer state. The episode-to-document payload ratio therefore reflects different record contents and encodings.

`peak_mlx_active_bytes` measures the total peak MLX active allocation during an arm. Resetting the peak counter starts at the current live allocation, so tensors still live from earlier arms can contribute to the baseline. Model state, temporary tensors and that baseline make this a noisy measurement. Read it independently of the logical buffer payload.

Reproduce from the repository root in an environment with MLX and pytest installed. The commands use the seed, architecture and update defaults described above. The runner appends one JSON line for each completed architecture and seed, with the resolved run settings and per-arm results. Use fresh output paths for a new run. These commands write to temporary files outside the checkout. A local `runs/` directory is also gitignored for raw JSON and JSONL artifacts. The published results in this document are aggregates, so verifying them from per-seed records requires having the original artifacts or rerunning the benchmark.

```bash
PYTHONPATH=./src python3 -m tmt.runtime.metal_matrix --dim 256 --output /tmp/tmt-metal-256.jsonl
PYTHONPATH=./src python3 -m tmt.runtime.metal_matrix --dim 128 --output /tmp/tmt-metal-128.jsonl
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src python3 -m pytest -q -p no:cacheprovider
```

The recorded runs used MLX 0.32.5 on `Device(gpu, 0)` with Metal available. The `dim=256` matrix ran first. Timings, especially for Titans and the repeated adapter-base LM measurement, varied substantially and should not be treated as stable hardware scaling factors.

Commit `e50a855` and the two preceding matrix commits carry a local MacBook author name and email in their Git metadata. Before opening any public upstream PR, squash or rebase those commits with the GitHub noreply identity for both author and committer.

## Results

The `dim=128` comparison reports the four-layer, five-seed parameter, LM throughput and total wall-clock matrix. The `dim=256` report includes those measurements and the full recall, memory, arm timing and detach results. Both runs used the same runner, which collects per-arm recall, memory and detach data at either dimension. Each table entry is the mean ± sample SD across five seeds, unless a smaller sample is marked. LM throughput counts 4,096 optimized byte targets. Total wall time covers initialization, LM, warmup, all six methods and evaluation, including synchronization and exact adapter detach checks. Times can vary with host load. The adapter LM row measures the base architecture before adapter attachment.

| Architecture | 128 params | 256 params | 128 LM tok/s | 256 LM tok/s | 128 total wall s | 256 total wall s |
| --- | --- | --- | --- | --- | --- | --- |
| tmt0 | 263169 | 921345 | 28,241 ± 3,261 | 18,089 ± 4,644 | 1.95 ± 0.37 | 2.51 ± 0.46 |
| tmt1 | 263681 | 920321 | 20,446 ± 1,733 | 16,179 ± 1,202 | 2.52 ± 0.45 | 2.99 ± 0.41 |
| gdn | 263177 | 921353 | 9,519 ± 2,673 | 9,705 ± 445 | 5.62 ± 2.82 | 4.63 ± 0.21 |
| cms | 263193 | 921369 | 9,964 ± 4,048 | 10,397 ± 1,464 | 4.63 ± 1.32 | 4.23 ± 0.27 |
| titans | 263181 | 921357 | 2,117 ± 93 | 337 ± 253 | 19.15 ± 0.44 | 103.59 ± 31.37 |
| tmt0 + Modular Adapter | 266249 | 925449 | 37,555 ± 301 | 7,075 ± 8,912 | 1.51 ± 0.02 | 3.79 ± 1.69 |

### dim=256 recall

**Wake-to-Sleep exposure and target budget.** Wake-to-Sleep Uniform KL optimizes 16 episode targets per update, or 256 across 16 sleep updates, and processes another 1,024 targets during wake. The other arms optimize 256 document targets per update, or 4,096 across 16 updates, giving Wake-to-Sleep 16× fewer optimization targets. Wake ingests only the Save-format lines in `corpus.base[:32]` and `corpus.shift[:32]`. The other arms' document streams include both Save and Read formats. Both differences affect how the recall and timing comparisons should be interpreted.

Revision is conditional obsolete-to-correct reversal, expressed as a percentage. A dash means no eligible facts in any seed.

| Architecture | Method | Unchanged % | New % | Updated % | Revised % |
| --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 43.8 ± 18.2 | 95.0 ± 8.1 | 50.0 ± 21.7 | 51.5 ± 34.1 |
| tmt0 | 1:1 CE Replay | 61.2 ± 24.8 | 90.0 ± 7.1 | 23.8 ± 5.2 | 19.9 ± 11.5 |
| tmt0 | Wake-to-Sleep Uniform KL | 48.8 ± 17.9 | 26.2 ± 5.2 | 20.0 ± 13.5 | 21.4 ± 6.2 |
| tmt0 | Plain LwF | 50.0 ± 10.8 | 80.0 ± 14.9 | 40.0 ± 14.4 | 47.0 ± 18.0 |
| tmt0 | Selective Conflict-Masked LwF | 51.2 ± 20.9 | 95.0 ± 8.1 | 50.0 ± 15.3 | 51.7 ± 23.2 |
| tmt0 | 10%-Buffer Hybrid | 56.2 ± 13.3 | 95.0 ± 8.1 | 47.5 ± 16.3 | 50.7 ± 26.0 |
| tmt1 | Online | 55.0 ± 18.4 | 78.8 ± 16.9 | 47.5 ± 23.2 | 62.2 ± 21.9 |
| tmt1 | 1:1 CE Replay | 60.0 ± 13.0 | 83.8 ± 16.9 | 18.8 ± 11.7 | 32.7 ± 11.3 |
| tmt1 | Wake-to-Sleep Uniform KL | 37.5 ± 14.0 | 25.0 ± 9.9 | 20.0 ± 14.3 | 26.3 ± 16.1 |
| tmt1 | Plain LwF | 40.0 ± 15.7 | 68.8 ± 18.2 | 38.8 ± 5.2 | 41.0 ± 15.7 |
| tmt1 | Selective Conflict-Masked LwF | 41.2 ± 13.0 | 72.5 ± 14.4 | 43.8 ± 14.7 | 50.9 ± 19.2 |
| tmt1 | 10%-Buffer Hybrid | 46.2 ± 13.0 | 72.5 ± 19.1 | 37.5 ± 14.7 | 46.0 ± 13.0 |
| gdn | Online | 46.2 ± 13.7 | 63.8 ± 14.9 | 50.0 ± 7.7 | 60.1 ± 9.9 |
| gdn | 1:1 CE Replay | 63.8 ± 9.3 | 55.0 ± 14.3 | 37.5 ± 12.5 | 48.8 ± 14.2 |
| gdn | Wake-to-Sleep Uniform KL | 42.5 ± 12.8 | 28.8 ± 9.5 | 21.2 ± 14.4 | 37.5 ± 19.9 |
| gdn | Plain LwF | 51.2 ± 14.3 | 46.2 ± 15.1 | 35.0 ± 9.5 | 56.6 ± 7.7 |
| gdn | Selective Conflict-Masked LwF | 35.0 ± 10.5 | 66.2 ± 15.7 | 52.5 ± 15.7 | 75.7 ± 13.5 |
| gdn | 10%-Buffer Hybrid | 48.8 ± 15.6 | 66.2 ± 8.4 | 47.5 ± 9.5 | 73.8 ± 14.1 |
| cms | Online | 48.8 ± 5.2 | 53.8 ± 11.4 | 51.2 ± 11.2 | 68.7 ± 13.6 |
| cms | 1:1 CE Replay | 58.8 ± 13.0 | 42.5 ± 20.9 | 43.8 ± 12.5 | 48.0 ± 27.9 |
| cms | Wake-to-Sleep Uniform KL | 42.5 ± 16.8 | 25.0 ± 4.4 | 15.0 ± 7.1 | 18.2 ± 20.1 |
| cms | Plain LwF | 42.5 ± 11.2 | 32.5 ± 17.9 | 37.5 ± 8.8 | 53.0 ± 16.7 |
| cms | Selective Conflict-Masked LwF | 48.8 ± 5.2 | 55.0 ± 14.3 | 48.8 ± 6.8 | 61.7 ± 12.4 |
| cms | 10%-Buffer Hybrid | 56.2 ± 4.4 | 60.0 ± 13.0 | 53.8 ± 8.4 | 70.5 ± 12.7 |
| titans | Online | 45.0 ± 16.8 | 76.2 ± 9.3 | 81.2 ± 8.8 | 88.0 ± 12.8 |
| titans | 1:1 CE Replay | 87.5 ± 0.0 | 66.2 ± 10.5 | 46.2 ± 11.4 | 50.6 ± 17.3 |
| titans | Wake-to-Sleep Uniform KL | 62.5 ± 14.0 | 27.5 ± 13.0 | 13.8 ± 12.0 | 21.3 ± 18.6 |
| titans | Plain LwF | 55.0 ± 14.3 | 53.8 ± 11.4 | 51.2 ± 8.1 | 58.9 ± 12.1 |
| titans | Selective Conflict-Masked LwF | 45.0 ± 14.9 | 60.0 ± 12.2 | 68.8 ± 17.1 | 75.1 ± 21.7 |
| titans | 10%-Buffer Hybrid | 61.2 ± 10.3 | 66.2 ± 13.7 | 70.0 ± 9.3 | 79.5 ± 8.7 |
| tmt0 + Modular Adapter | Online | 43.8 ± 15.9 | 27.5 ± 3.4 | 22.5 ± 11.4 | 29.7 ± 21.5 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 56.2 ± 20.7 | 26.2 ± 9.3 | 12.5 ± 4.4 | 15.8 ± 6.8 |
| tmt0 + Modular Adapter | Wake-to-Sleep Uniform KL | 53.8 ± 14.4 | 26.2 ± 5.2 | 13.8 ± 8.1 | 9.8 ± 10.4 |
| tmt0 + Modular Adapter | Plain LwF | 45.0 ± 14.3 | 30.0 ± 5.2 | 16.2 ± 9.5 | 20.1 ± 12.6 |
| tmt0 + Modular Adapter | Selective Conflict-Masked LwF | 47.5 ± 16.9 | 30.0 ± 5.2 | 18.8 ± 14.0 | 22.3 ± 20.9 |
| tmt0 + Modular Adapter | 10%-Buffer Hybrid | 52.5 ± 13.0 | 33.8 ± 5.6 | 16.2 ± 10.5 | 20.1 ± 12.6 |

### dim=256 memory and arm time

Bytes are as defined above. Peak MLX active bytes include all live MLX tensors, not only the buffer. Arm wall time includes wake where applicable and excludes evaluation.

| Architecture | Method | Anchor bytes | Prior buffer bytes | Peak buffer payload bytes | Peak MLX active bytes | Arm wall s |
| --- | --- | --- | --- | --- | --- | --- |
| tmt0 | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 129,008,636 ± 30,841,006 | 0.19 ± 0.00 |
| tmt0 | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 130,539,230 ± 28,234,635 | 0.18 ± 0.01 |
| tmt0 | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 99,233,832 ± 30,812,207 | 0.63 ± 0.34 |
| tmt0 | Plain LwF | 3,685,380 ± 0 | 0 ± 0 | 0 ± 0 | 133,911,631 ± 35,531,642 | 0.26 ± 0.01 |
| tmt0 | Selective Conflict-Masked LwF | 3,685,380 ± 0 | 0 ± 0 | 0 ± 0 | 139,857,474 ± 37,372,034 | 0.26 ± 0.01 |
| tmt0 | 10%-Buffer Hybrid | 3,685,380 ± 0 | 96 ± 0 | 96 ± 0 | 135,419,543 ± 33,918,377 | 0.27 ± 0.01 |
| tmt1 | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 134,745,766 ± 24,429,045 | 0.23 ± 0.01 |
| tmt1 | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 134,767,863 ± 23,021,859 | 0.45 ± 0.46 |
| tmt1 | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 91,811,015 ± 29,919,361 | 0.51 ± 0.03 |
| tmt1 | Plain LwF | 3,681,284 ± 0 | 0 ± 0 | 0 ± 0 | 119,327,815 ± 30,645,917 | 0.31 ± 0.01 |
| tmt1 | Selective Conflict-Masked LwF | 3,681,284 ± 0 | 0 ± 0 | 0 ± 0 | 119,785,858 ± 31,176,037 | 0.31 ± 0.01 |
| tmt1 | 10%-Buffer Hybrid | 3,681,284 ± 0 | 96 ± 0 | 96 ± 0 | 127,165,210 ± 30,699,278 | 0.32 ± 0.01 |
| gdn | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 109,564,079 ± 30,605,263 | 0.41 ± 0.03 |
| gdn | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 104,260,827 ± 25,440,811 | 0.41 ± 0.03 |
| gdn | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 95,321,632 ± 22,632,748 | 0.63 ± 0.01 |
| gdn | Plain LwF | 3,685,412 ± 0 | 0 ± 0 | 0 ± 0 | 113,923,351 ± 23,379,415 | 0.59 ± 0.05 |
| gdn | Selective Conflict-Masked LwF | 3,685,412 ± 0 | 0 ± 0 | 0 ± 0 | 113,371,914 ± 22,790,710 | 0.56 ± 0.02 |
| gdn | 10%-Buffer Hybrid | 3,685,412 ± 0 | 96 ± 0 | 96 ± 0 | 109,498,198 ± 25,301,692 | 0.57 ± 0.03 |
| cms | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 136,534,426 ± 28,038,999 | 0.35 ± 0.02 |
| cms | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 137,851,241 ± 36,270,384 | 0.35 ± 0.04 |
| cms | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 109,702,141 ± 36,455,474 | 0.73 ± 0.07 |
| cms | Plain LwF | 3,685,476 ± 0 | 0 ± 0 | 0 ± 0 | 134,717,787 ± 43,866,490 | 0.51 ± 0.02 |
| cms | Selective Conflict-Masked LwF | 3,685,476 ± 0 | 0 ± 0 | 0 ± 0 | 134,715,266 ± 43,871,326 | 0.49 ± 0.02 |
| cms | 10%-Buffer Hybrid | 3,685,476 ± 0 | 96 ± 0 | 96 ± 0 | 142,384,936 ± 43,867,435 | 0.50 ± 0.04 |
| titans | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 2,400,712,778 ± 23,460,874 | 7.55 ± 0.63 |
| titans | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 2,408,244,758 ± 23,432,944 | 7.57 ± 0.54 |
| titans | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 812,814,639 ± 23,470,762 | 5.51 ± 2.91 |
| titans | Plain LwF | 3,685,428 ± 0 | 0 ± 0 | 0 ± 0 | 2,450,606,417 ± 23,560,246 | 10.41 ± 0.74 |
| titans | Selective Conflict-Masked LwF | 3,685,428 ± 0 | 0 ± 0 | 0 ± 0 | 2,458,255,600 ± 23,588,085 | 10.42 ± 0.54 |
| titans | 10%-Buffer Hybrid | 3,685,428 ± 0 | 96 ± 0 | 96 ± 0 | 2,454,611,770 ± 23,623,339 | 10.15 ± 0.39 |
| tmt0 + Modular Adapter | Online | 0 ± 0 | 0 ± 0 | 0 ± 0 | 97,511,228 ± 15,453,049 | 0.12 ± 0.10 |
| tmt0 + Modular Adapter | 1:1 CE Replay | 0 ± 0 | 1,024 ± 0 | 1,024 ± 0 | 91,056,821 ± 15,462,335 | 0.08 ± 0.00 |
| tmt0 + Modular Adapter | Wake-to-Sleep Uniform KL | 0 ± 0 | 545,792 ± 0 | 1,091,584 ± 0 | 92,726,243 ± 15,442,474 | 0.66 ± 0.27 |
| tmt0 + Modular Adapter | Plain LwF | 3,685,380 ± 0 | 0 ± 0 | 0 ± 0 | 81,131,018 ± 18,891,156 | 0.28 ± 0.29 |
| tmt0 + Modular Adapter | Selective Conflict-Masked LwF | 3,685,380 ± 0 | 0 ± 0 | 0 ± 0 | 81,211,191 ± 18,880,333 | 0.15 ± 0.01 |
| tmt0 + Modular Adapter | 10%-Buffer Hybrid | 3,685,380 ± 0 | 96 ± 0 | 96 ± 0 | 81,278,252 ± 18,891,854 | 0.15 ± 0.01 |

All 30 dim=256 adapter method/seed detach checks had a maximum absolute held-out logit difference of exactly `0.0`; warmup parameters were also exactly equal.
