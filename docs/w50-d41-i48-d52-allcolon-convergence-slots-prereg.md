# Wave 50 preregistration · D#41 × I#48 × D#52

Wave 50 starts from the 52-topic Showcase at `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. Wave 48 at `0740f696` used 550 updates and ten held-out seeds. Beyond-window recall was 46.12% for soft KV, 44.71% for stabilized soft KV, 44.38% for supervised in-place KV, 35.00% for global attention and 25.34% for hard end-to-end KV. The shorter budget left open whether additional updates or a wider soft bank can improve recall under twelve syntactically identical writes competing for eight unique-key addresses.

## Task and data

Use the Wave 48 generator. A 177-byte synthetic episode contains the eight distinct keys A–H and exactly twelve `K:V` bindings. Four keys receive a second binding with a different value. There are twelve additional unbound W/X/Y/Z values. Lowercase filler and punctuation contain no binding marker or semicolon. All keys can occur in the final `?K` query and all writes use the same colon. The latest binding for the queried key supplies the answer. Temporal order and repeated keys carry revision information.

Use 128 four-choice probes per seed at each exact lag of 16, 48, 80 and 128 bytes. Each lag contains two probes per key × answer × revised-status combination. Define beyond-window recall as the average at 48, 80 and 128 bytes. On revised queries, score latest-of-four, stale-of-four and latest-of-two, pooled over all lags. Report per-lag integer counts and pooled counts so overwrite consistency can be checked. Four-choice and two-choice chance are 25% and 50%. Ties favor the lower value index.

Use the eight Wave 48 train documents and its dev document `docs/w38b-i15-d52-kg-2hop-clean.md`, all from pinned Showcase blobs. Use `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md` for held-out prose. All eleven paths resolve to the same Git blobs as Wave 48. Normalize and filter paragraphs and sentences against train and dev and require both held-out documents to contribute. Reset state per paragraph and score from the second byte through LF. The registered holdout has 3,363 transitions with training-only add-0.5 unigram and contextual bigram references of 4.849528671 and 4.084264981 BPB.

## Arms and training

| Arm | Backbone parameters | Total parameters | Attention/KV bytes | Auxiliary supervision |
| --- | ---: | ---: | ---: | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | None |
| `tmt0_global_attn` | 2,545 | 15,186 | 20,580 | None |
| `gdn_salience_kv_e2e_s8` | 2,594 | 15,235 | 888 | None |
| `gdn_soft_kv_e2e_ortho_s8` | 2,595 | 15,236 | 768 | None |
| `gdn_soft_kv_e2e_ortho_s16` | 2,595 | 15,236 | 1,536 | None |
| `gdn_salience_kv_sup_inplace_s8` | 2,594 | 15,235 | 888 | Address cross-entropy and balanced salience BCE |

Counts include each ortho arm's trainable `log_temperature` scalar and global attention's trainable `score_scale` scalar, which multiplies the reader output as in Wave 48. Compute spread as (max − min) / min separately for total and backbone, with a 2.00% ceiling. The exact spreads are 50/15,186 and 50/2,545, respectively. Measure peak persistent attention arrays over 256 streamed prose bytes.

Keep the Wave 48 backbone and reader mechanics for the five carried arms. Hard E2E uses append-style top-eight admission with rank quantization at 1/1024 after clipping to ±32 and later-write tie breaks. Supervised in-place admission overwrites a cosine match above 0.80, otherwise it evicts the weakest slot. Global and hard readers apply a 0.004 per-byte age penalty. Soft readers use continuous erase/write with occupancy normalization, log-occupancy read bias, a zero null slot, and a prefix that excludes the current token's offer. Both use a gate offset of −1.2, 0.25 current-token key weight, and softplus temperature initialized to 4. Neither receives a slot-balance loss.

S8 uses fixed, unit-norm H8 rows padded into the 10-D key space. S16 retains the same 10-D stored keys and values and routes in 16 dimensions to fit the orthogonal H16 basis. Its address vector concatenates the learned key with 0.25 times the first six coordinates of the normalized older/delimiter context plus 0.0625 times the first six coordinates of the normalized current embedding. This adds no learned weights. The S16 stream also caches the preceding normalized 24-D embedding for its next salience computation, accounting for 96 of the 1,536 B. The S16 contrast jointly changes capacity and the routing basis. The synthetic working set is eight unique keys, so the idealized unique-key load is 100% for S8 and 50% for S16. Actual learned soft occupancy can be positive in all slots. The 1,536 B S16 stream state is 13.40× smaller than the 20,580 B global attention state.

Use Adam at 0.003 with betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. Each update uses eight recall episodes, two per lag, with jitter of ±4, ±8, ±8 and ±8 bytes. Sample answer and revised status independently. Train on twelve 48-input-byte prose excerpts per update. Use separate seed-derived recall-train, recall-eval and prose-train RNG streams. All arms optimize answer cross-entropy with weight 1 and prose next-byte cross-entropy with weight 2.5. The supervised arm alone adds address cross-entropy over the twelve bindings and balanced salience BCE, each at weight 1. Its salience teacher marks eight latest writes positive and four stale writes plus twelve noise values negative. Evaluation receives byte tokens only on every arm.

## Freeze gates and locked execution

Dev seeds are `11, 22, 33`. Train calibration on seed 11 only. The held-out seed list is `9931001, 9931012, 9931023, 9931034, 9931045, 9931056, 9931067, 9931078`. A search of reachable project and agent-operations Git history before the Wave 50 additions returned zero hits. The local Swarm board at `35c3b5583af1af209f53e0aef188ddef6ff6520c` also returned zero hits.

Run on Host R WSL1 with `/root/tmt-venv-cpu/bin/python`, `nice -n 10` and `--workers 3`. Fix OpenBLAS, OMP and MKL thread counts to one. Use 1,125 updates for all six arms. The revised seed-11 quality gate requires at least 50% beyond-window recall for supervised in-place S8 and at least 70% for label-free S16. The supervised threshold accounts for contention from twelve all-colon offers in eight slots. Eight unique keys give an ideal in-place bank room for all latest values, so 50% is a calibration threshold. Use the original seed-11 S16 cell and run S16 on seeds 22 and 33 with `--mode stability`. Require zero of three seeds below 40% and a three-seed mean of at least 65%. Each seed-11 arm must beat the dev unigram by at least 0.50 BPB and strictly beat the dev bigram. Simulate 48 held-out cells in registered seed and arm order, assigning the next cell to the least-loaded of three workers using measured seed-11 cell wall times. The revised duration cap is 2,400 s. Require each of the 264 untrained lag results across 66 cells to stay strictly below 45%.

Require at least 135 targeted tests to pass under both umasks 0077 and 0022. The causality test changes future bytes and requires exactly 0.0 maximum prefix-logit difference on all six arms across the three dev seeds at initialization and with σ = 0.5 parameter perturbations. Model parameters, floating-point stream state, scans and logits use MLX float32. Hard-bank ranks and positions use int32. Sequence-to-stream error must be strictly below 1e-5 at initialization and no larger than 1e-5 + 2e-6 × max absolute logit after perturbation. The reduction orders can differ across sequence and stream. Exact causality is measured within the same float32 path. BPB conversion, Student-t and Holm calculations use binary64 on journal scalars, after the model's float32 loss reduction. The independent quadrature audit checks binary64 raw and adjusted p-values to absolute error below 1e-12. Frozen carry and trace buffers must stay exactly zero through three optimizer updates.

Freeze the five protocol, code and test files as a direct child of Showcase only after all gates pass. Pin the controls, original seed-11 calibration and S16 stability artifact LF SHA-256 digests in this document. Acquire the exclusive, no-follow mode-0600 lock under the mode-0700 root `/var/tmp/tmt-w50-d41-i48-d52-allcolon-convergence-slots`. Sync lock file and directory before opening held-out prose. Run 48 cells once, append and sync each row and the terminal metadata, then publish the canonical JSON. Rebuild the payload independently from the journal and verify Student-t tails and Holm adjustments. Commit the report as the sixth file after verification. Repeat the targeted tests under both umasks.

## Contrasts and decisions

Use paired, two-sided Student t over the eight held-out seeds, df = 7 and α = 0.05. Adjust a single recall family of 96 tests (12 contrasts × eight metrics) and a separate prose BPB family of 12 tests. The eight recall metrics are four per-lag rates, beyond-window recall, and the three overwrite rates. Each contrast is left minus right. Report raw and Holm p-values for every test.

| Left | Right |
| --- | --- |
| Ortho S8 | Hard E2E |
| Ortho S16 | Ortho S8 |
| Ortho S16 | Hard E2E |
| Hard E2E | Pure GDN |
| Ortho S8 | Pure GDN |
| Ortho S16 | Pure GDN |
| Global attention | Pure GDN |
| Ortho S8 | Global attention |
| Ortho S16 | Global attention |
| Supervised in-place | Ortho S8 |
| Supervised in-place | Ortho S16 |
| Supervised in-place | Hard E2E |

For each soft arm, report whether mean beyond-window recall reaches 60% and 75%. A supported barrier break also requires a positive difference against hard E2E and Holm p < 0.05 for the beyond-window contrast. Evaluate headroom on the paired S16 minus S8 contrast. Report a joint recall/prose pass for any arm that reaches 60% recall, beats the held-out unigram by at least 0.50 BPB and strictly beats the bigram. The S8 Wave 48 comparison is descriptive across different seed cohorts. Report seed variation and exact parameters and state bytes alongside means.

## Initial pre-freeze calibration outcome

The 1,125-update seed-11 calibration completed on Host R WSL1 in 267.18 seconds at nice 10 with three workers, Python 3.14.4 and MLX 0.32.5 on CPU. All 66 untrained cells passed, with maximum observed lag recall of 33.59375%. All six trained arms met the prose gate. The supervised in-place arm reached 58.33% against its original 80% gate. The best soft arm, S16, reached 81.77% against the original 65% gate. The greedy 48-cell projection was 2,093.42 seconds, above the original 1,800-second cap. The original protocol's 1,000-update timing fallback required passing recall at 1,125 updates. The original gates blocked freeze before any held-out access.

| Arm | Beyond-window dev recall | Dev prose BPB | Cell wall seconds |
| --- | ---: | ---: | ---: |
| `pure_gdn` | 26.82% (103/384) | 3.543893 | 114.73 |
| `tmt0_global_attn` | 23.18% (89/384) | 3.689336 | 118.66 |
| `gdn_salience_kv_e2e_s8` | 24.22% (93/384) | 3.590478 | 122.67 |
| `gdn_soft_kv_e2e_ortho_s8` | 52.86% (203/384) | 3.611980 | 128.94 |
| `gdn_soft_kv_e2e_ortho_s16` | 81.77% (314/384) | 3.613298 | 148.26 |
| `gdn_salience_kv_sup_inplace_s8` | 58.33% (224/384) | 3.624765 | 135.86 |

The WSL evidence directory is `/var/tmp/tmt-w50-dev.yIDsxaF1`. Control artifact SHA-256 is `22a17074b065cac2ee4b8e525a688b01f42aa4f9bf6ad72c3c03766ecc584765`. Calibration artifact SHA-256 is `aadafbb1a514e20ccb9c5c04ed2fb05b6cc4fb8ec8fd4ce427cd9a41be103ebe`. The control maximum, per-arm recall, BPB values and schedule estimate were recomputed independently from the JSON rows.

The targeted suite passed 182 tests under umask 0077 in 27.51 seconds and under umask 0022 in 27.17 seconds. Both runs include the 36 exact causality and streaming parity cases over the six arms, three dev seeds and two perturbation levels.

The Host R full suite recorded 2,527 passed, one skipped and one failed in 852.65 seconds. Its failure, `test_optimizer_traces_once`, reproduced on a clean checkout of the pinned Showcase commit with the same assertion (20 optimizer calls versus a maximum of two). The Wave 50 CLI help also ran from a fresh `tmt init` workspace.

## Pre-freeze amendment

The revised gates above were authorized after inspecting the initial seed-11 results and before creating a freeze commit or opening the held-out cohort. The original calibration and its original decision remain recorded above. Keep the same six arms, update count, seeds, learning objectives, all-colon generator, prose sources and held-out contrasts. The additional S16 stability check uses only the already registered dev seeds. Its results determine whether the revised calibration can proceed to freeze.

The original seed-11 evidence passed the revised supervised (58.33% ≥ 50%), S16 (81.77% ≥ 70%), prose, and projected-runtime (2,093.42 s ≤ 2,400 s) gates. The two additional S16 cells used the same 1,125-update configuration and control evidence on Host R WSL1 at nice 10 with three worker slots.

| S16 dev seed | Beyond-window recall | Cell wall seconds |
| --- | ---: | ---: |
| 11 | 81.77% (314/384) | 148.26 |
| 22 | 100.00% (384/384) | 100.85 |
| 33 | 26.82% (103/384) | 101.43 |
| Mean | 69.53% (801/1,152) | |

The three-seed mean exceeded 65%. Seed 33 fell below 40%, for one collapse where the gate required zero. The runtime rejected the evidence at the stability gate. The freeze was blocked before creating the held-out directory or opening the cohort.

The S16 stability artifact is `/var/tmp/tmt-w50-dev.yIDsxaF1/stability-1125.json` with SHA-256 `3ffc32b5c0cfef8d5b436360ebe7b972c0edd5ab2f4cff226f47fbccf9b8722a`. The amended targeted suite passed 183 tests under umask 0077 in 26.79 seconds and under umask 0022 in 26.18 seconds.

## Run 4 stabilization amendment

Run at most two development trials before freezing. Each uses 1,125 updates, all six arms on seed 11 and S16 on seeds 22 and 33. Trial 1 uses Adam at 0.003. If it fails the freeze gates, Trial 2 changes only the learning rate to 0.0035. Both trials weight the answer cross-entropy by 3.0, following Wave 49, and the prose cross-entropy by 2.5. Both soft readers use a write-gate offset of −0.4. For S8 and S16, add 0.05 times the sum over slots of the squared difference between the mean recall-batch write rate and 1/S. Each slot's mean is taken over the batch and token positions, using the actual sigmoid-gated write rates. The penalty uses model activations and receives zero address or salience labels. The supervised S8 arm retains its original two teachers. All episodes use the original all-colon generator.

Replace the separate seed-11 S16 quality threshold with a three-seed S16 gate of zero seeds below 40% and mean recall of at least 65%. Retain the seed-11 supervised threshold of 50%, the six-arm prose gates, and the 2,400-second projection cap. If neither trial qualifies to freeze under the strict rule, a recipe with exactly one seed below 40%, at least two seeds at or above 65%, and a mean at or above 65% may freeze once it meets the other gates. If both recipes qualify for that rule, select the higher S16 dev mean, then the lower projected runtime. Report counts and rates of held-out seeds below 40% for each arm. Two dev trials can show recurrence of a collapse, with causal claims about its source left open.

Recompute the 18 untrained controls using only dev seeds and the revised gate offset. Check the held-out untrained controls in their locked cells, before training each cell. Pin the selected seed-11 calibration and stability artifacts and the new control artifact in the freeze.

Validate exact integer parameter counts against the registered table and freshly instantiated models. Bound prose bytes and keep negative log-likelihood below 1,000,000 nats. Validate normal positive durations before calculating finite throughput. For each lag with `h` correct answers, the revised latest-of-four count must lie between `max(0, h - 64)` and `min(h, 64)`. Pooled revised counts must equal the sum of their lag counts. Journal readers reject malformed or recursively nested JSON as `JournalError`. Audit reconstructs the exact corpus manifest and compares its lowercase SHA-256 digests with the recorded values.

### Trial 1 · Learning rate 0.003

All 18 dev controls passed, with a maximum lag recall of 31.25%. All six seed-11 arms passed the prose gates. The 48-cell projection was 2,144.17 seconds. Supervised S8 recalled 32.03%, below the 50% threshold.

| Arm | Seed-11 beyond-window recall | Dev prose BPB | Cell wall seconds |
| --- | ---: | ---: | ---: |
| `pure_gdn` | 23.96% | 3.541257 | 108.41 |
| `tmt0_global_attn` | 25.26% | 3.730243 | 112.20 |
| `gdn_salience_kv_e2e_s8` | 23.96% | 3.600640 | 116.62 |
| `gdn_soft_kv_e2e_ortho_s8` | 63.28% | 3.668091 | 140.64 |
| `gdn_soft_kv_e2e_ortho_s16` | 89.06% | 3.666688 | 163.95 |
| `gdn_salience_kv_sup_inplace_s8` | 32.03% | 3.650496 | 146.89 |

The Run 4 control artifact SHA-256 is `011707ccade634236b7b3f58f2c74bfd71a2380b6832f867de27306411051dee`. The Trial 1 seed-11 artifact SHA-256 is `b337e8db6e22a9e6150a1d9af9e5827b8fe4d34282965f758457d2e4d3ee9ad0`.

S16 scored 89.06% (342/384), 68.75% (264/384), and 68.49% (263/384) on seeds 11, 22, and 33. The mean was 75.43% (869/1,152), with zero collapses. The stability artifact SHA-256 is `d97b9b93c1bed6ce7e4525591cbbf6ff2bf3ba45928411f7c1fd55e68252e872`. The strict S16 gate passed. Seed-11 supervised S8 blocked freeze, triggering the single learning-rate fallback.

### Trial 2 · Learning rate 0.0035

All six seed-11 arms passed the prose gates. The 48-cell projection was 2,031.16 seconds. Supervised S8 recalled 52.86%, clearing the 50% threshold.

| Arm | Seed-11 beyond-window recall | Dev prose BPB | Cell wall seconds |
| --- | ---: | ---: | ---: |
| `pure_gdn` | 24.74% | 3.501899 | 115.35 |
| `tmt0_global_attn` | 40.62% | 3.779383 | 120.18 |
| `gdn_salience_kv_e2e_s8` | 23.70% | 3.614972 | 121.90 |
| `gdn_soft_kv_e2e_ortho_s8` | 23.44% | 3.604884 | 124.68 |
| `gdn_soft_kv_e2e_ortho_s16` | 89.32% | 3.725523 | 137.95 |
| `gdn_salience_kv_sup_inplace_s8` | 52.86% | 3.672417 | 127.76 |

The Trial 2 seed-11 artifact SHA-256 is `428fb4c966a2d6cc277479e1fe8db098b218f3f9388b6fe75ef5a86e954b4aa9`.

S16 scored 89.32% (343/384), 72.40% (278/384), and 100.00% (384/384) on seeds 11, 22, and 33. The mean was 87.24% (1,005/1,152), with zero collapses. Trial 2 passed the strict rule and is selected at learning rate 0.0035. The runner leaves the bimodal fallback disabled. Before freeze, 188 tests passed under umask 0077 in 40.10 seconds and under umask 0022 in 41.16 seconds.

- Controls LF SHA-256 `011707ccade634236b7b3f58f2c74bfd71a2380b6832f867de27306411051dee`
- Dev LF SHA-256 `428fb4c966a2d6cc277479e1fe8db098b218f3f9388b6fe75ef5a86e954b4aa9`
- Stability LF SHA-256 `b3f5928a18caa1b2eea63e378c52a4b13963adbf508c237d02fca97c786f51dc`
