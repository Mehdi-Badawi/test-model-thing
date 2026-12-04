# Wave 53 preregistration · D#41 × I#48 × D#52

Wave 53 starts from the 52-topic Showcase at `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. The Wave 48 all-colon benchmark removed the `:` versus `;` delimiter cue, but its fixed lag anchors `{30, 78, 110, 142}` and the `(anchor - 2) % 3` stride grid left a positional cue. The Codex Showcase audit of Wave 48 (`b4f00c42`) found that a key-blind predictor reading only colon positions reached 5,856/6,144 = 95.31% accuracy. Wave 53 is the first TMT benchmark that removes both the delimiter role cue and the positional or grid role cue. It tests whether label-free Hadamard soft KV with 8 or 16 slots can learn content-addressed recall from byte tokens alone, alongside real two-document prose.

## Task and data

A 159-byte episode has the query `?K` at indices 157 and 158 (`QUERY = 158`). All twelve bindings are three-byte `K:V` triples with the same colon. There are eight distinct keys A–H. Four keys receive a second binding with a different value, so twelve bindings carry eight latest values and four stale ones. Twelve additional unbound W/X/Y/Z noise bytes and lowercase filler fill the rest. No semicolon occurs. The latest binding for the queried key supplies the answer, and four-choice and two-choice chance are 25% and 50%.

Positions have no stride, grid or anchor. The twelve value-byte index sets are drawn uniformly from all sets that fit in `[2, QUERY - 2]` with centre-to-centre spacing of at least three. The sampler maps the 12 sorted draws from `range(133)` to `2 + s_i + 2i`. A uniform shuffle then assigns the eight keys plus the four revised duplicates to the twelve sorted positions, so the earlier duplicate is the stale write. The queried key is drawn independently of the positions. The eight latest values hold each of the four values exactly twice, the queried key takes the answer, and each stale value differs from its own latest value. Colon positions and the value histogram therefore carry no information about the queried key or the answer.

Evaluation uses 1,024 episodes per seed, balanced at 16 per queried key × answer × revised-status cell, with the same episodes for every arm. Lag is the distance from the query index to the queried key's latest value byte. Lags run from 2 to 156. Report recall by continuous bands: In-Window `lag ≤ 24`, Mid `25..64`, Far `65..104` and Deep `105..156`. Beyond-window recall pools Mid, Far and Deep. The bands partition the episodes, with episode counts that vary by seed (seed 11: 223, 319, 255, 227; 801 beyond-window). On revised episodes, score latest-of-four, stale-of-four and latest-of-two, pooled over bands, with per-band integer counts retained. Ties favor the lower value index.

Use the eight Wave 48 train documents and the dev document `docs/w38b-i15-d52-kg-2hop-clean.md`, all from pinned Showcase blobs. Use `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md` for held-out prose. Normalize and filter paragraphs and sentences against train and dev and require both held-out documents to contribute. Reset state per paragraph and score from the second byte through LF. The registered holdout has 3,363 transitions with training-only add-0.5 unigram and contextual bigram references of 4.849528671 and 4.084264981 BPB.

## Key-blind cue control

The control runs before the freeze on at least 4,096 generated episodes (balanced 64 per cell) and is pinned in the controls artifact. Each predictor family chooses its reader on a disjoint 2,048-episode fit set and is scored on the test set. The position-only family reads the value of one binding chosen from colon positions alone: the j-th binding from the end (12 readers) or the binding nearest each lag from 2 through 156 (155 readers). The full-context family adds 27 score readers that weigh latest, stale and unbound value bytes with weights in {−1, 0, 1} and sees everything except the queried key byte. Both families must score at most 30% on all test episodes and on beyond-window episodes. Chance is 25%, but conditioning on a beyond-window query excludes the last 24 bytes as possible locations for the queried binding, so a mid-episode reader can exceed 25% mechanically. The registered result was 25.73% overall (1,054/4,096, reader `lag:93`) and 28.07% beyond-window (904/3,220, reader `lag:81`) for both families. The unit test repeats the control on 4,096 episodes. A planted fixed-lag anchor is detected by the same readers.

## Arms and training

| Arm | Backbone parameters | Total parameters | Attention/KV bytes | Auxiliary supervision |
| --- | ---: | ---: | ---: | --- |
| `pure_gdn` | 2,572 | 15,213 | 0 | None |
| `tmt0_global_attn` | 2,545 | 15,186 | 20,580 | None |
| `gdn_soft_kv_e2e_s8` | 2,595 | 15,236 | 768 | None |
| `gdn_soft_kv_e2e_s16` | 2,595 | 15,236 | 1,536 | None |
| `gdn_soft_kv_e2e_s16_bal` | 2,595 | 15,236 | 1,536 | None |
| `gdn_salience_kv_sup_inplace_s16` | 2,594 | 15,235 | 1,592 | Address cross-entropy and balanced salience BCE |

Counts include each soft arm's trainable `log_temperature` scalar and global attention's trainable `score_scale` scalar. The spread (max − min) / min is 50/2,545 = 1.96% for backbone parameters and 50/15,186 = 0.33% for total parameters, below the 2.00% ceiling. Peak persistent attention arrays are measured over 256 streamed prose bytes. The S16 stream caches the preceding normalized 24-D embedding, accounting for 96 of its 1,536 B, and the supervised in-place bank uses 16 slots.

The soft readers keep the Wave 50 mechanics: continuous erase/write with occupancy normalization, log-occupancy read bias, a zero null slot, a prefix that excludes the current token's offer, 0.25 current-token key weight and a softplus temperature initialized to 4. S8 routes in the 10-D key space with fixed unit-norm H8 rows. S16 and S16-balanced route in 16 dimensions with fixed orthonormal H16 rows, appending 0.25 times six lexical coordinates. Arms 1–5 receive no address or salience labels. S8 and S16 use a write-gate offset of −1.2 and no balance loss. S16-balanced uses a write-gate offset of −0.4 and adds 0.05 times the sum over slots of the squared difference between the mean write rate of each slot (over batch and token positions) and 1/16. The penalty uses model activations only. The supervised arm admits offers into its 16-slot in-place bank with the Wave 50 rule: overwrite a cosine match above 0.80, otherwise evict the weakest slot. It alone adds address cross-entropy over the twelve bindings and balanced salience BCE at weight 1 each, and its salience teacher marks the eight latest writes positive and the four stale writes plus twelve noise values negative. Global attention applies a 0.004 per-byte age penalty. Evaluation receives byte tokens only on every arm.

Use Adam at 0.0035 with betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. Each update uses eight recall episodes with independent random answer, revised status and queried key, and twelve 48-input-byte prose excerpts. Separate seed-derived recall-train, recall-eval and prose-train RNG streams are used. All arms optimize answer cross-entropy with weight 3 and prose next-byte cross-entropy with weight 2.5.

## Freeze gates and locked execution

Dev seeds are `11, 22, 33`. The held-out seed list is `9951001, 9951012, 9951023, 9951034, 9951045, 9951056, 9951067, 9951078`. The held-out seeds are not opened before the freeze. The unit tests replace them with synthetic seeds, so no held-out episode layout is generated and no model is scored on one before the freeze commit.

Run on Host R WSL1 with `/root/tmt-venv-cpu/bin/python`, an explicit `PYTHONPATH` pointing at the clone's `src`, `nice -n 10` and `--workers 2`. Fix OpenBLAS, OMP and MKL thread counts to one. The update budget is calibrated on dev seeds 11, 22 and 33 with all six arms at no more than 1,125 updates. The only blocking pre-freeze gates are a non-finite training loss and a projected 48-cell held-out wall time above 2,400 s, simulated with the measured mean dev wall time per arm and two workers assigned the next cell to the least-loaded worker. Dev recall and prose results are recorded descriptively. Weak dev recall without positional cues is honest difficulty, and does not block the freeze. The 18 untrained dev controls must stay strictly below 45% on every lag band and beyond-window, and each held-out untrained control is checked in its locked cell before training.

Require every targeted test to pass under both umasks 0077 and 0022. The causality test changes future bytes and requires exactly 0.0 maximum prefix-logit difference on all six arms across the three dev seeds at initialization and with σ = 0.5 perturbations. Model parameters, floating-point stream state, scans and logits use MLX float32. Sequence-to-stream error must be strictly below 1e-5 at initialization and no larger than 1e-5 + 2e-6 × max absolute logit after perturbation. BPB conversion, Student-t and Holm calculations use binary64 on journal scalars. The independent quadrature audit checks binary64 raw and adjusted p-values to absolute error below 1e-12. Frozen carry and trace buffers must stay exactly zero through three optimizer updates.

Hardened validators from the Wave 49 audit apply from day one. The `umask` test fixture depends on `tmp_path`. `audit_journal(evidence=True)` recomputes corpus SHA-256 digests, document manifests, record and exclusion counts and the training-only baselines, verifies that the freeze is a real direct child of the base that adds the five registered files, checks that the preregistration at the freeze pins the locked digests, and converts any stray fault into `JournalError`. The count polytope checks every band: `max(0, h − (n − r)) ≤ latest ≤ min(h, r)`, `latest ≤ pair ≤ r − stale` and `stale ≤ r − latest`, with pooled counts equal to their bands, and band totals recomputed from the registered evaluation set. Integer and range checks run before arithmetic (`0 < bytes ≤ 10^6`, nats below 10^6), so `10**400` is rejected without `OverflowError`. Stream durations must be normal floats with finite throughput per row and pooled, and the terminal `wall_seconds` must be positive, finite and bounded. Journal readers reject malformed, duplicate-key, `NaN`, `1e999` and 100,000-deep JSON as `JournalError`.

Freeze the five protocol, code and test files as a direct child of the Showcase only after all gates pass, and pin the controls and dev artifact LF SHA-256 digests in this document. Acquire the exclusive, no-follow mode-0600 lock under the mode-0700 root `/var/tmp/tmt-w53-d41-i48-d52-zero-pos-cue-jittered-allcolon`. Sync the lock file and directory before opening held-out prose. Run 48 cells once, append and sync each row and the terminal metadata, then publish the canonical JSON. Rebuild the payload independently from the journal and verify Student-t tails and Holm adjustments. Commit the report as the sixth file after verification, and repeat the targeted tests under both umasks.

## Contrasts and decisions

Use paired, two-sided Student t over the eight held-out seeds, df = 7 and α = 0.05. Adjust a single recall family of 96 tests (12 contrasts × eight metrics) and a separate prose BPB family of 12 tests. The eight recall metrics are the four lag-band rates, beyond-window recall, and the three overwrite rates. Each contrast is left minus right. Report raw and Holm p-values for every test.

| Left | Right |
| --- | --- |
| S8 | Pure GDN |
| S16 | S8 |
| S16 balanced | S16 |
| S16 | Pure GDN |
| S16 balanced | Pure GDN |
| Global attention | Pure GDN |
| S8 | Global attention |
| S16 | Global attention |
| S16 balanced | Global attention |
| Supervised in-place S16 | S8 |
| Supervised in-place S16 | S16 |
| Supervised in-place S16 | S16 balanced |

For each arm, report whether mean beyond-window recall exceeds the 30% key-blind ceiling and reaches 60% and 75%, and count the held-out seeds below 40%. Only a beyond-window mean of at least 60%, with a positive contrast and Holm p < 0.05 against both pure GDN and global attention, supports content-addressed recall without positional cues. Evaluate headroom on the paired S16 minus S8 contrast and the effect of the balance regularizer on the S16-balanced minus S16 contrast. Report a joint recall/prose pass for any arm that reaches 60% recall, beats the held-out unigram by at least 0.50 BPB and strictly beats the bigram. Treat the supervised in-place arm as a label-supervised upper-bound reference. The Wave 48 and Wave 50 numbers are descriptive comparisons across different generators and seed cohorts. Report seed variation, exact parameters and state bytes alongside means.

## Pre-freeze calibration outcome

The single dev calibration used 1,125 updates for all six arms on dev seeds 11, 22 and 33 (18 cells) on Host R WSL1 at nice 10 with two workers, Python 3.14.4 and MLX 0.32.5 on CPU, in 797.30 s. All 18 untrained controls passed, with a maximum band recall of 36.12%. Training losses were finite in every cell. The measured mean cell wall times were 75.3 s (pure GDN), 76.8 s (global), 79.5 s (S8), 90.8 s (S16), 87.5 s (S16 balanced) and 97.7 s (supervised). The greedy 48-cell projection over two workers was 2,076.52 s, within the 2,400 s cap, so both blocking gates passed. Dev recall is descriptive and gated nothing.

| Arm | Dev beyond-window recall (3 seeds) | Per-seed correct of ~803 | Dev prose BPB |
| --- | ---: | --- | ---: |
| `pure_gdn` | 25.05% | 207, 197, 200 | 3.515898 |
| `tmt0_global_attn` | 36.69% | 367, 313, 204 | 3.725916 |
| `gdn_soft_kv_e2e_s8` | 59.62% | 723, 206, 508 | 3.632914 |
| `gdn_soft_kv_e2e_s16` | 34.53% | 385, 232, 215 | 3.589872 |
| `gdn_soft_kv_e2e_s16_bal` | 27.17% | 230, 200, 225 | 3.615400 |
| `gdn_salience_kv_sup_inplace_s16` | 52.35% | 590, 395, 276 | 3.682059 |

The dev unigram and bigram references are 4.812775 and 4.047318 BPB over 3,444 bytes. Recall without positional cues is honest difficulty and seed-unstable: S8 reached 90.3% on seed 11 and 25.7% on seed 22, and the balanced S16 arm stayed near the key-blind ceiling. The protocol freezes and runs held-out anyway. No gate, recipe or hyperparameter changed after the dev results. Before the freeze, 310 targeted tests passed under umask 0077 (36.62 s) and umask 0022 (25.49 s).


## Evidence pins

- Controls LF SHA-256 `0d0f94ecbd638ce1ebb48828c6bedad49b6099e90313370c46322d6871bfb880`
- Dev LF SHA-256 `b5726355cc09508fbc4bd1f473ad7e3d541858753040f82caf2d9ce6d388cb3a`
