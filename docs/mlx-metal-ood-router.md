# Wave 17: contrastive OOD routing on Metal

## Protocol and interpretation

Implementation, hyperparameters, and tests were frozen at `8752320ecaa57ff1049e79d082c62cc7bd479161` before the first held-out run. Development used seeds 11 and 22 only; held-out seeds are 132, 143, and 154. The frozen runner executed on native Apple Silicon using MLX 0.32.5 and `Device(gpu, 0)`. This is a synthetic single-revision benchmark, not the eight-night benchmark or evidence of general-language routing. Results below are means ± sample standard deviations across three seeds; values in parentheses follow seed order 132, 143, 154. Each seed contributes 32 in-slot queries, 16 warmup-only off-keys, and four never-seen off-keys. Repeated dimensions and slot counts are paired evaluations, not independent samples.

The router subtracts the hidden vector for the same context with its symbol replaced by `?`, normalizes that contrast, and compares it to enrollment and background contrast vectors. It activates only if the nearest enrollment cosine is at least 0.94 and exceeds the nearest background cosine. The enrollment vectors come from the 32 Save-template shift documents, and farthest-first clustering assigns them to K slots. Inference uses content-addressable cosine memory over those 32 enrolled contrast vectors and compares against 32 background contrast vectors from the `unchanged` base documents. This is what “no lookup” means here: inference has no exact-key dictionary or key-to-slot table. The 16 `warmup_only` off-keys are the same `unchanged` keys used as background negatives during router enrollment. Updated base documents are excluded from the background using corpus membership during preparation.

The runner assumes a single symbol followed by its target and optional period and determines the symbol position from the row end. Storage grows with enrollment and background documents. Each query performs a second model forward pass for the neutral contrast.

The `never_seen` probes use the fixed four-letter set `{w, x, y, z}` in every development and held-out seed. For a given dimension, the 12 held-out `never_seen` trials are four identical probe rows repeated across three model initialization seeds. The training corpus is also shuffled by seed. `K=2` and `K=4` share identical `active` decisions, since K changes the slot assignment and the gate uses the same enrollment and background scores. The four keys never appear in training documents, so rejection may reflect untrained byte embeddings rather than OOD discrimination.

The seed-11 development diagnostic at dimension 512 measured maximum raw cosines of 0.9941–0.9948 for `{w, x, y, z}` against shift prototypes. Same-context contrast reduced those maxima to 0.5596–0.8398. Those four keys were inspected when selecting the 0.94 threshold on development seeds 11 and 22 with a zero margin, so their identities are not independent of calibration. The score reduction is consistent with a contextual common component or anisotropy. The downstream `feat/mlx-metal-adapter-recall-fix` branch reports per-seed OOD results for 16 symbols disjoint from both training and the development symbol set.

The typo replaces a context byte in `Save c0de`, and the shifted query prepends `Please `. Accuracy is correct-slot activations divided by all in-slot queries. In-slot precision is correct-slot activations divided by in-slot activations. Off-key activation is reported separately. Expected slots come from each fact’s Save enrollment query and are used only for scoring.

The active-normalized adapter sums the mean token loss of each occupied slot, excluding off-gated rows. The baseline averages loss over the whole batch, including rows with zero adapter gate. Both use the same router, rank-8 adapter, optimizer schedule, inputs and updates. Each of the five arms receives 16 optimizer updates and processes 4,096 CE targets; 1:1 Replay substitutes 2,048 base targets. Full-model Online, Selective LwF, and Replay update the base; the two adapter arms freeze it, so trainable parameters and compute differ. Active targets for both adapters were 4,096 per run except dimension 512 seed 132, where they were 3,712; this applies at both K values. Every one of the 24 adapter arms checked standard fact-query logits and base parameters against the warmup reference with exact detach difference **0.0**.

Averaging across all active rows does not by itself remove per-slot dilution when every row is assigned to some slot. The per-slot objective changes weighting for uneven slot populations, but multiplying a slot gradient is largely canceled by Adam’s adaptive normalization (apart from numerical, momentum, and weight-decay effects). The held-out results do not establish that gradient normalization closes the adapter recall gap.

## Routing results

The table shows precision and accuracy as mean ± SD percentages, followed by each seed’s correct/activated/total counts. The seed mean for in-slot accuracy was at least 96.9%. The lowest individual-seed result was 30/32 (93.75%). An unactivated query lowers accuracy and is excluded from the precision denominator. The off-key rows show activations/total per seed. Each `0/20` combines 16 background-negative keys with four `never_seen` keys. Only those four keys were unseen in training and enrollment, and all four were inspected during development.

| Dimension | K | Query | Precision % | Accuracy % | Per seed: correct / active / total |
| ---: | ---: | --- | ---: | ---: | --- |
| 256 | 2 | exact | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 2 | altered | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 2 | typo | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 2 | shifted | 100.0 ± 0.0 | 99.0 ± 1.8 | 32/32/32, 31/31/32, 32/32/32 |
| 256 | 4 | exact | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 4 | altered | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 4 | typo | 100.0 ± 0.0 | 100.0 ± 0.0 | 32/32/32, 32/32/32, 32/32/32 |
| 256 | 4 | shifted | 100.0 ± 0.0 | 99.0 ± 1.8 | 32/32/32, 31/31/32, 32/32/32 |
| 512 | 2 | exact | 100.0 ± 0.0 | 99.0 ± 1.8 | 31/31/32, 32/32/32, 32/32/32 |
| 512 | 2 | altered | 100.0 ± 0.0 | 99.0 ± 1.8 | 32/32/32, 32/32/32, 31/31/32 |
| 512 | 2 | typo | 100.0 ± 0.0 | 97.9 ± 3.6 | 32/32/32, 32/32/32, 30/30/32 |
| 512 | 2 | shifted | 100.0 ± 0.0 | 96.9 ± 3.1 | 31/31/32, 32/32/32, 30/30/32 |
| 512 | 4 | exact | 100.0 ± 0.0 | 99.0 ± 1.8 | 31/31/32, 32/32/32, 32/32/32 |
| 512 | 4 | altered | 100.0 ± 0.0 | 99.0 ± 1.8 | 32/32/32, 32/32/32, 31/31/32 |
| 512 | 4 | typo | 100.0 ± 0.0 | 97.9 ± 3.6 | 32/32/32, 32/32/32, 30/30/32 |
| 512 | 4 | shifted | 100.0 ± 0.0 | 96.9 ± 3.1 | 31/31/32, 32/32/32, 30/30/32 |

| Dimension | K | Off-key set | False activation % | Per seed: active / total |
| ---: | ---: | --- | ---: | --- |
| 256 | 2 | off_key | 0.0 ± 0.0 | 0/20, 0/20, 0/20 |
| 256 | 2 | warmup_only | 0.0 ± 0.0 | 0/16, 0/16, 0/16 |
| 256 | 2 | never_seen | 0.0 ± 0.0 | 0/4, 0/4, 0/4 |
| 256 | 4 | off_key | 0.0 ± 0.0 | 0/20, 0/20, 0/20 |
| 256 | 4 | warmup_only | 0.0 ± 0.0 | 0/16, 0/16, 0/16 |
| 256 | 4 | never_seen | 0.0 ± 0.0 | 0/4, 0/4, 0/4 |
| 512 | 2 | off_key | 0.0 ± 0.0 | 0/20, 0/20, 0/20 |
| 512 | 2 | warmup_only | 0.0 ± 0.0 | 0/16, 0/16, 0/16 |
| 512 | 2 | never_seen | 0.0 ± 0.0 | 0/4, 0/4, 0/4 |
| 512 | 4 | off_key | 0.0 ± 0.0 | 0/20, 0/20, 0/20 |
| 512 | 4 | warmup_only | 0.0 ± 0.0 | 0/16, 0/16, 0/16 |
| 512 | 4 | never_seen | 0.0 ± 0.0 | 0/4, 0/4, 0/4 |

## Single-revision recall

Percent recall is over 16 facts per partition. Each cell is mean ± SD followed by the individual seeds in parentheses. Baseline full-model arms are repeated across K because they start from the same seed and use the same data and budget.

| Dimension | K | Method | Unchanged % | New % | Updated % |
| ---: | ---: | --- | ---: | ---: | ---: |
| 256 | 2 | Active-Normalized OOD Multi-Slot | 54.2 ± 13.0 (50.0, 68.8, 43.8) | 31.2 ± 0.0 (31.2, 31.2, 31.2) | 35.4 ± 3.6 (31.2, 37.5, 37.5) |
| 256 | 2 | Zero-Gated Baseline Multi-Slot | 54.2 ± 13.0 (50.0, 68.8, 43.8) | 31.2 ± 0.0 (31.2, 31.2, 31.2) | 35.4 ± 7.2 (31.2, 31.2, 43.8) |
| 256 | 2 | Online | 62.5 ± 6.2 (68.8, 62.5, 56.2) | 87.5 ± 6.2 (87.5, 93.8, 81.2) | 47.9 ± 9.5 (37.5, 56.2, 50.0) |
| 256 | 2 | Selective LwF | 39.6 ± 20.1 (25.0, 62.5, 31.2) | 70.8 ± 21.9 (50.0, 93.8, 68.8) | 47.9 ± 13.0 (37.5, 62.5, 43.8) |
| 256 | 2 | 1:1 Replay | 75.0 ± 16.5 (68.8, 93.8, 62.5) | 81.2 ± 6.2 (75.0, 87.5, 81.2) | 18.8 ± 16.5 (12.5, 6.2, 37.5) |
| 256 | 4 | Active-Normalized OOD Multi-Slot | 54.2 ± 13.0 (50.0, 68.8, 43.8) | 33.3 ± 3.6 (31.2, 37.5, 31.2) | 45.8 ± 21.9 (25.0, 68.8, 43.8) |
| 256 | 4 | Zero-Gated Baseline Multi-Slot | 54.2 ± 13.0 (50.0, 68.8, 43.8) | 37.5 ± 6.2 (43.8, 37.5, 31.2) | 41.7 ± 15.7 (25.0, 56.2, 43.8) |
| 256 | 4 | Online | 62.5 ± 6.2 (68.8, 62.5, 56.2) | 87.5 ± 6.2 (87.5, 93.8, 81.2) | 47.9 ± 9.5 (37.5, 56.2, 50.0) |
| 256 | 4 | Selective LwF | 39.6 ± 20.1 (25.0, 62.5, 31.2) | 70.8 ± 21.9 (50.0, 93.8, 68.8) | 47.9 ± 13.0 (37.5, 62.5, 43.8) |
| 256 | 4 | 1:1 Replay | 75.0 ± 16.5 (68.8, 93.8, 62.5) | 81.2 ± 6.2 (75.0, 87.5, 81.2) | 18.8 ± 16.5 (12.5, 6.2, 37.5) |
| 512 | 2 | Active-Normalized OOD Multi-Slot | 41.7 ± 9.5 (31.2, 50.0, 43.8) | 31.2 ± 0.0 (31.2, 31.2, 31.2) | 25.0 ± 22.5 (18.8, 6.2, 50.0) |
| 512 | 2 | Zero-Gated Baseline Multi-Slot | 41.7 ± 9.5 (31.2, 50.0, 43.8) | 29.2 ± 9.5 (18.8, 31.2, 37.5) | 25.0 ± 18.8 (25.0, 6.2, 43.8) |
| 512 | 2 | Online | 43.8 ± 16.5 (31.2, 37.5, 62.5) | 81.2 ± 10.8 (68.8, 87.5, 87.5) | 45.8 ± 15.7 (31.2, 62.5, 43.8) |
| 512 | 2 | Selective LwF | 50.0 ± 16.5 (37.5, 68.8, 43.8) | 83.3 ± 9.5 (75.0, 93.8, 81.2) | 37.5 ± 10.8 (43.8, 25.0, 43.8) |
| 512 | 2 | 1:1 Replay | 47.9 ± 15.7 (31.2, 62.5, 50.0) | 70.8 ± 13.0 (56.2, 75.0, 81.2) | 27.1 ± 14.4 (18.8, 18.8, 43.8) |
| 512 | 4 | Active-Normalized OOD Multi-Slot | 41.7 ± 9.5 (31.2, 50.0, 43.8) | 35.4 ± 3.6 (37.5, 37.5, 31.2) | 37.5 ± 16.5 (31.2, 25.0, 56.2) |
| 512 | 4 | Zero-Gated Baseline Multi-Slot | 41.7 ± 9.5 (31.2, 50.0, 43.8) | 31.2 ± 6.2 (31.2, 37.5, 25.0) | 39.6 ± 15.7 (37.5, 25.0, 56.2) |
| 512 | 4 | Online | 43.8 ± 16.5 (31.2, 37.5, 62.5) | 81.2 ± 10.8 (68.8, 87.5, 87.5) | 45.8 ± 15.7 (31.2, 62.5, 43.8) |
| 512 | 4 | Selective LwF | 50.0 ± 16.5 (37.5, 68.8, 43.8) | 83.3 ± 9.5 (75.0, 93.8, 81.2) | 37.5 ± 10.8 (43.8, 25.0, 43.8) |
| 512 | 4 | 1:1 Replay | 47.9 ± 15.7 (31.2, 62.5, 50.0) | 70.8 ± 13.0 (56.2, 75.0, 81.2) | 27.1 ± 14.4 (18.8, 18.8, 43.8) |

## Process sampling and verification

A one-second process sampler observed 0 of 24 samples with another Python/pytest command matching the targeted TMT runtime, Titans, or Metal benchmark patterns. This detects only those command-line patterns, does not identify every Metal client or actual GPU utilization, and does not establish an isolated GPU. Throughput was not used for conclusions.

Before freeze, the complete pytest suite ran with Metal as the default device: **267 passed in 42.91s**. New tests exercised CPU and Metal OOD rejection, inactive-row and per-slot loss gradients, a `run_one` smoke run, budget accounting, and exact detached-base parity. The held-out runner completed all 12 dimension/seed/K configurations from the freeze commit. The post-run complete Metal pytest suite also passed: **267 passed in 40.52s**.

The completed Claude audit `R-AUDIT-CLAUDE-MLX-OOD-ROUTER` recorded **264 passed, 3 skipped (Metal)** on CPU. Remediation adds CPU tests for post-training base-parameter drift and off-key rejection by the background comparison above the cosine threshold, and checks `stress()` counts in the `run_one` smoke test.

The Metal-only `main()` CLI requires `--seeds` and `--output`, defaults to dimensions 256 and 512 with K of 2 and 4, and appends one JSONL record per configuration. The smoke test calls `run_one` directly. Keep raw JSONL artifacts under the ignored `runs/` directory and leave them untracked.

Before opening a public or upstream PR, rebase or squash the five stacked `.local`-authored, pre-`3080d8b` ancestors onto `3080d8b` using a GitHub noreply identity. The inclusive `84cfb17..30b1762` span comprises `84cfb17`, `f9e217d`, `e50a855`, `7519f31`, and `30b1762`.
