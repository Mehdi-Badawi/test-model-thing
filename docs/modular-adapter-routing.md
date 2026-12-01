# Label-free modular adapter routing at dim 128

The rank-eight decoder adapter adds a residual to a frozen, two-layer TMT0 byte model. At a key query, the output is the base logits plus the adapter residual scaled by `alpha`. The router counts occurrences of the content key in completed adapter updates. It computes `alpha = strength * min(1, count / full_support)`. A zero count gives exact base logits. The adapter trains with the parent benchmark's full-window cross-entropy objective.

The input boundary extracts the content key from the record format. The same key field is visible during training and at query time. The router receives that key and keeps its own counts. Its API has no fields for task IDs, seed, night, partition, values, or wrapper bytes. The full wrapper remains visible to the underlying byte model. The self and oracle arms apply the residual at the query prediction. Always-Attached applies the same residual at every position, reproducing the parent arm. The oracle has privileged knowledge of which keys belong to the adaptation stream and gives the reference for ideal routing by membership with this residual.

## Protocol and dev freeze

- **Dim-128 shift.** Uses the corpus and budgets from `70fe692`. The warmup learns 16 unchanged and 16 obsolete associations. The shift introduces 16 new keys and revises all 16 obsolete associations.
- **Four-night continual learning.** A separate seeded stream warms up 16 permanent keys and 16 keys reserved for later revisions. Each night adds eight keys and revises eight. Nights 2–4 draw revisions from the warmup and prior nights. Retained probes score the latest values of earlier adapted keys that received no write that night. Every arm carries its learned state across nights.
- **Matched optimization.** Warmup uses 32 updates and 8,192 next-byte targets. Each arm then spends 16 updates and 4,096 targets per shift or night. Online and the adapter use current data. CE Replay interleaves 2,048 current and 2,048 historical targets. Wake-to-Sleep optimizes one terminal target per replay episode and additionally observes 1,024 wake targets on the shift, or 768 on night 1 plus 256 on each remaining night. Wake observations run with the slow optimizer frozen. Sleep carries its episode buffer across nights.
- **Scoring.** Both workloads query with the unseen `Rave code -> ` wrapper. Recall chooses among four bytes, and answer NLL uses the full vocabulary. Unchanged BPB delta uses all next-byte positions in the unchanged probes and subtracts the frozen warmup value. Reversal measures correct-over-obsolete order among keys that favored the obsolete byte at warmup. Exact detachment compares all metrics and margins and checks every frozen parameter and optimizer-state array.

Candidates were evaluated only on dev seeds 11, 22, and 33. The selection criterion was mean answer NLL on new, updated, and retained groups when present. It averages groups and nights within each seed, then seeds within each workload, then gives each workload equal weight.

| Strength | Full support | Shift NLL | Four-night NLL | Selection score |
| --- | --- | --- | --- | --- |
| 0.25 | 1 | 5.944 | 6.026 | 5.985 |
| 0.25 | 16 | 7.084 | 6.026 | 6.555 |
| 0.50 | 1 | 3.979 | 3.728 | 3.853 |
| 0.50 | 16 | 5.944 | 3.728 | 4.836 |
| 0.75 | 1 | 2.800 | 2.590 | 2.695 |
| 0.75 | 16 | 4.892 | 2.590 | 3.741 |
| **1.00** | **1** | **2.406** | **2.347** | **2.377** |
| 1.00 | 16 | 3.979 | 2.347 | 3.163 |

The selected router activates fully after a key's first observed adapter update. Dev seed 11 reproduced the parent result of 37.5% unchanged recall with Always-Attached. Both Self-Routed and Detached gave 100.0%.

Freeze commit `c20b1c2c81d3d9350da2cc81ea074f616140bc8d` contains the implementation, benchmark, tests, and dev selection. The reported held-out run used this exact commit. Before constructing evaluation data, the CLI checks that the supplied SHA equals the clean checkout's HEAD and that the manifest declares the dev seeds. The recorded freeze SHA identifies the commit to use for reproduction. Held-out seeds are 44, 55, 66, 77, and 88.

## Held-out results

Self-Routed matched Oracle-Routed on all recorded metrics in all 25 seed-by-session evaluations. Each key the oracle marks active has already appeared in the adapter's observed stream by scoring time. With the selected one-observation threshold, the two gates therefore coincide. This comparison checks whether online key support recovers oracle membership on these streams.

Each paired cell gives four-choice recall percent and answer NLL in nats. The shift table averages five seeds. The four-night table averages seed-night results and includes retained probes from nights 2–4.

Recall, answer NLL, and reversal use the same query position across arms. Full-window BPB also reflects where the residual is applied. Always-Attached uses every position, while Self-Routed and Oracle-Routed use a fixed query-position mask along with their per-key gates. Full-window BPB differences between those policies therefore combine position masking and key routing. The BPB delta below is the detachment check against the frozen warmup. Detachment exactly matched every warmup partition and margin, with 100.0% unchanged recall and a BPB delta of exactly zero across both workloads.

### Dim-128 shift

| Arm | Unchanged | New | Updated | Reversal % |
| --- | --- | --- | --- | --- |
| Online | 23.8 / 3.362 | 98.8 / 0.233 | 97.5 / 0.309 | 97.5 |
| 1:1 CE Replay | 100.0 / 0.178 | 93.8 / 0.479 | 62.5 / 0.991 | 62.5 |
| Wake-to-Sleep (token-matched) | 100.0 / 0.041 | 86.2 / 1.266 | 0.0 / 3.294 | 0.0 |
| Always-Attached Adapter | 37.5 / 4.964 | 31.2 / 3.319 | 51.2 / 2.847 | 63.7 |
| Self-Routed Adapter | 100.0 / 0.030 | 31.2 / 3.319 | 51.2 / 2.847 | 63.7 |
| Oracle-Routed Adapter | 100.0 / 0.030 | 31.2 / 3.319 | 51.2 / 2.847 | 63.7 |
| Modular Adapter detached | 100.0 / 0.030 | 31.2 / 5.732 | 0.0 / 13.435 | 0.0 |

| Seed | Always unchanged % | Self unchanged % | Detached unchanged % | Detached BPB delta |
| --- | --- | --- | --- | --- |
| 44 | 18.75 | 100.00 | 100.00 | 0.000 |
| 55 | 31.25 | 100.00 | 100.00 | 0.000 |
| 66 | 25.00 | 100.00 | 100.00 | 0.000 |
| 77 | 62.50 | 100.00 | 100.00 | 0.000 |
| 88 | 50.00 | 100.00 | 100.00 | 0.000 |

### Four-night continual learning

| Arm | Unchanged | New | Updated | Retained |
| --- | --- | --- | --- | --- |
| Online | 24.1 / 2.924 | 100.0 / 0.089 | 100.0 / 0.073 | 57.6 / 1.649 |
| 1:1 CE Replay | 97.8 / 0.198 | 99.4 / 0.200 | 85.0 / 0.535 | 78.4 / 0.525 |
| Wake-to-Sleep (token-matched) | 100.0 / 0.037 | 91.9 / 1.115 | 13.8 / 1.896 | 51.4 / 1.659 |
| Always-Attached Adapter | 40.6 / 4.170 | 35.0 / 2.552 | 56.2 / 1.793 | 34.2 / 3.773 |
| Self-Routed Adapter | 100.0 / 0.022 | 35.0 / 2.552 | 56.2 / 1.793 | 34.2 / 3.773 |
| Oracle-Routed Adapter | 100.0 / 0.022 | 35.0 / 2.552 | 56.2 / 1.793 | 34.2 / 3.773 |
| Modular Adapter detached | 100.0 / 0.022 | 27.5 / 6.204 | 15.0 / 10.089 | 15.9 / 9.295 |

#### Unchanged by night

| Arm | Night 1 | Night 2 | Night 3 | Night 4 |
| --- | --- | --- | --- | --- |
| Online | 40.0 / 1.989 | 26.2 / 2.854 | 10.0 / 3.533 | 20.0 / 3.319 |
| 1:1 CE Replay | 97.5 / 0.131 | 97.5 / 0.192 | 97.5 / 0.231 | 98.8 / 0.236 |
| Wake-to-Sleep (token-matched) | 100.0 / 0.030 | 100.0 / 0.045 | 100.0 / 0.036 | 100.0 / 0.037 |
| Always-Attached Adapter | 40.0 / 4.936 | 33.8 / 6.133 | 42.5 / 3.140 | 46.2 / 2.471 |
| Self-Routed Adapter | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 |
| Oracle-Routed Adapter | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 |
| Modular Adapter detached | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 | 100.0 / 0.022 |

#### Retained by night

| Arm | Night 1 | Night 2 | Night 3 | Night 4 |
| --- | --- | --- | --- | --- |
| Online | - | 65.0 / 1.355 | 54.5 / 1.650 | 53.1 / 1.941 |
| 1:1 CE Replay | - | 75.0 / 0.539 | 79.1 / 0.493 | 81.2 / 0.544 |
| Wake-to-Sleep (token-matched) | - | 46.7 / 1.968 | 53.6 / 1.488 | 53.8 / 1.521 |
| Always-Attached Adapter | - | 33.3 / 4.395 | 37.3 / 3.431 | 31.9 / 3.494 |
| Self-Routed Adapter | - | 33.3 / 4.395 | 37.3 / 3.431 | 31.9 / 3.494 |
| Oracle-Routed Adapter | - | 33.3 / 4.395 | 37.3 / 3.431 | 31.9 / 3.494 |
| Modular Adapter detached | - | 10.0 / 9.843 | 19.1 / 9.324 | 18.8 / 8.719 |

Self-routing removed the residual's interference with warmup facts while preserving its performance on adapted keys. The shared residual still interfered with earlier adaptations. At night 4, Self-Routed retained 31.9% of earlier adapted facts and CE Replay retained 81.2%. This benchmark exposes a stable content key at both write and query time. It leaves shared keys with conflicting contexts and unstructured prompts untested.

## Reproduce on Host R WSL1

Use the existing CPU environment from the repository root. The full suite runs with the requested toolchain and cache paths.

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

To reproduce the dev selection and the held-out measurements, use a clean checkout of the freeze commit and write output files to the temporary directory.

```bash
git switch --detach c20b1c2c81d3d9350da2cc81ea074f616140bc8d
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/python \
  scripts/benchmark_adapter_routing.py --dev "$TMPDIR/routing-dev-freeze.json" \
  --json "$TMPDIR/routing-dev.json"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src ~/tmt-venv-cpu/bin/python \
  scripts/benchmark_adapter_routing.py --held-out c20b1c2c81d3d9350da2cc81ea074f616140bc8d \
  --json "$TMPDIR/routing-held-out.json"
```

Use Windows Git for the checkout command when the worktree's Git pointer uses a Windows drive path.

### Full pytest output

```text
........................................................................ [ 30%]
........................................................................ [ 60%]
........................................................................ [ 90%]
.......................                                                  [100%]
239 passed in 337.44s (0:05:37)
```

The routing tests change wrappers, answer bytes, and evaluation partitions while checking the exact input received at the gate. They also check observation order, mixed zero and nonzero gates, optimizer budgets, the four-night key history, and the held-out CLI's freeze guard.
