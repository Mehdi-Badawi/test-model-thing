# Wave 44 results · D#41 × I#48 × D#52

Three arms cleared the joint recall and prose thresholds. Beyond-window recall reached **85.71%** for the supervised GDN bank, **85.42%** for the supervised SWA bank, and **68.75%** for global attention. The best @128 mean was **84.96%**. The supervised banks chose one of the two values assigned to the queried key on every revision probe, with roughly **28%** selecting the stale value.

Adding salience and address losses to the same GDN bank improved beyond-window recall by **60.84 percentage points** (Holm p = 9.19e-8) and four-choice latest-value accuracy by **45.56 points** (Holm p = 8.49e-7). The end-to-end GDN bank, pure GDN, and SWA clustered near four-choice chance beyond the window. Global attention used the same end-to-end supervision and showed the widest @128 range across seeds, from 20.31% to 85.16%.

With matched auxiliary supervision, the GDN and SWA banks differed by **0.29 points** in beyond-window recall (Holm p = 1). The GDN bank used **888 B** of logical attention/KV state versus **3,492 B** for the SWA bank. All six arms scored below the held-out bigram. Pure GDN had the lowest prose loss at **3.433075 BPB**.

[Preregistration](w44-d41-i48-d52-overload-selectivity-prose-prereg.md)

## Held-out recall and prose

Each lag has 1,024 four-choice queries across eight paired seeds. The overwrite columns pool 2,048 revised-key queries across all lags. Four-choice chance is 25%. The restricted latest-versus-stale comparison has 50% chance. Lower stale selection and lower prose BPB are favorable.

| Arm | @16 | @48 | @80 | @128 | Beyond window |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 24.51% | 25.68% | 25.98% | 25.49% | 25.72% |
| `gdn_salience_kv_e2e` | 25.78% | 25.10% | 24.32% | 25.20% | 24.87% |
| `gdn_salience_kv_sup` | 85.94% | 85.45% | 86.72% | 84.96% | 85.71% |
| `tmt0_swa` | 60.06% | 28.22% | 26.86% | 23.34% | 26.14% |
| `tmt0_swa_salience_kv_sup` | 87.21% | 84.77% | 86.52% | 84.96% | 85.42% |
| `tmt0_global_attn` | 69.04% | 69.43% | 69.63% | 67.19% | 68.75% |

| Arm | Latest of 4 | Stale of 4 | Latest of 2 | Prose BPB | Gain vs unigram | Joint pass |
| --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 25.63% | 24.76% | 50.39% | 3.433075 | +1.416454 | No |
| `gdn_salience_kv_e2e` | 25.98% | 25.10% | 50.44% | 3.547691 | +1.301838 | No |
| `gdn_salience_kv_sup` | 71.53% | 28.47% | 71.53% | 3.542816 | +1.306712 | Yes |
| `tmt0_swa` | 32.71% | 26.51% | 53.61% | 3.643377 | +1.206152 | No |
| `tmt0_swa_salience_kv_sup` | 71.73% | 28.27% | 71.73% | 3.620027 | +1.229502 | Yes |
| `tmt0_global_attn` | 55.91% | 34.18% | 60.74% | 3.637927 | +1.211602 | Yes |

The held-out unigram scored **4.849528671 BPB** and the bigram scored **4.084264981 BPB**. The held-out corpus contains 3,363 scored byte transitions in 11 paragraphs from two documents. The split-overlap filter excluded one paragraph.

| Held-out source | Paragraphs | Scored bytes | Normalized corpus LF SHA-256 |
| --- | --- | --- | --- |
| `docs/w28-i48-beyond-window-landmark-swa.md` | 3 | 1,062 | `52f75bf5b1efa51d29eb80e72fe7c233707edbdd6f624c206fa97ee0783cc697` |
| `docs/w39-d41-bpe-long-horizon-tying.md` | 8 | 2,301 | `2aedb12f74d967b775a30e82429201a14bdeaf30ed6a407e00490df69277d354` |

Seed ranges show how much the hardest lag and the revision scores varied.

| Arm | @128 range | Latest of 4 range | Latest of 2 range |
| --- | --- | --- | --- |
| `pure_gdn` | 20.31%–31.25% | 22.27%–28.52% | 47.27%–55.08% |
| `gdn_salience_kv_e2e` | 22.66%–26.56% | 22.27%–28.91% | 46.09%–56.25% |
| `gdn_salience_kv_sup` | 82.03%–90.62% | 67.19%–77.73% | 67.19%–77.73% |
| `tmt0_swa` | 18.75%–29.69% | 21.48%–38.67% | 47.27%–58.98% |
| `tmt0_swa_salience_kv_sup` | 78.91%–88.28% | 64.06%–79.30% | 64.06%–79.30% |
| `tmt0_global_attn` | 20.31%–85.16% | 29.69%–76.56% | 49.61%–76.56% |

## Parameter count, state and throughput

| Arm | Backbone params | Total params | Peak attention/KV B | Peak recurrent B | Pooled tok/s |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 2572 | 15213 | 0 | 384 | 547.2 |
| `gdn_salience_kv_e2e` | 2594 | 15235 | 888 | 240 | 371.2 |
| `gdn_salience_kv_sup` | 2594 | 15235 | 888 | 240 | 375.5 |
| `tmt0_swa` | 2544 | 15185 | 2660 | 288 | 722.7 |
| `tmt0_swa_salience_kv_sup` | 2592 | 15233 | 3492 | 288 | 449.4 |
| `tmt0_global_attn` | 2544 | 15185 | 20580 | 288 | 732.6 |

Backbone spread was 1.9654% and total spread was 0.3293%. Both passed the 2.00% cap. Streaming state includes the reader’s previous embedding, scalar position, persistent keys and values, and bank scores, positions, and pending scores when applicable. The separately reported recurrent state includes the encoder’s previous embedding and recurrent block state. The two subsystem counts each include the shared 96-byte previous embedding where attention is present. These are logical array bytes over a 256-byte stream. Peak allocator use and transient batched attention buffers fall outside this measurement. Pooled tok/s is total streamed bytes divided by summed per-cell streaming seconds under four-worker contention. It describes this Host R run.

## Pre-freeze calibration and untrained controls

Seed 11 used 1,375 updates. Its untrained controls came from the 66-cell check completed before any training. The maximum across all 264 four-choice seed–arm–lag controls was 34.38%. The locked run reproduced all 48 held-out control cells, including all 192 lag counts and the three revision counts per cell.

The dev unigram scored **4.812775249 BPB** and the bigram scored **4.047317753 BPB** over 3,444 scored byte transitions. The four-worker estimate was 1275.00 s.

| Arm | Dev @48 | Dev @80 | Dev @128 | Dev beyond | Dev BPB | Gain vs unigram | Gain vs bigram | Untrained dev max | Untrained held-out max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn` | 21.09% | 25.78% | 24.22% | 23.70% | 3.512455 | +1.300320 | +0.534862 | 31.25% | 34.38% |
| `gdn_salience_kv_e2e` | 26.56% | 32.81% | 29.69% | 29.69% | 3.684922 | +1.127854 | +0.362396 | 28.91% | 32.03% |
| `gdn_salience_kv_sup` | 85.94% | 81.25% | 84.38% | 83.85% | 3.656007 | +1.156769 | +0.391311 | 28.91% | 32.03% |
| `tmt0_swa` | 36.72% | 25.00% | 23.44% | 28.39% | 3.770045 | +1.042731 | +0.277273 | 28.91% | 31.25% |
| `tmt0_swa_salience_kv_sup` | 78.91% | 79.69% | 82.03% | 80.21% | 3.712105 | +1.100670 | +0.335213 | 28.91% | 33.59% |
| `tmt0_global_attn` | 80.47% | 78.91% | 81.25% | 80.21% | 3.778198 | +1.034578 | +0.269120 | 28.91% | 32.03% |

The exploratory seed-11 run used 1,100 updates. Its best beyond-window recall was 98.96%. Its recall and prose gates both passed. Its four-worker estimate was 1029.82 s. Only the final seed-11 run supplied the freeze gates.

## Registered paired Holm contrasts

Each estimate is first arm minus second across eight seeds. The two-sided paired Student-t tests use seven degrees of freedom. Holm families contain 88 recall tests and 11 prose tests. Recall entries give percentage-point difference and adjusted p-value.

| Contrast | @16 Δ / Holm p | @48 Δ / Holm p | @80 Δ / Holm p | @128 Δ / Holm p |
| --- | --- | --- | --- | --- |
| `pure_gdn` − `tmt0_swa` | -35.55 / 0.13971 | -2.54 / 1 | -0.88 / 1 | +2.15 / 1 |
| `gdn_salience_kv_e2e` − `tmt0_swa` | -34.28 / 0.13971 | -3.12 / 1 | -2.54 / 1 | +1.86 / 1 |
| `gdn_salience_kv_sup` − `tmt0_swa` | +25.88 / 0.525252 | +57.23 / 2.18047e-06 | +59.86 / 4.83026e-07 | +61.62 / 1.00654e-07 |
| `tmt0_swa_salience_kv_sup` − `tmt0_swa` | +27.15 / 0.3764 | +56.54 / 5.80299e-07 | +59.67 / 3.19581e-07 | +61.62 / 4.02805e-08 |
| `tmt0_global_attn` − `tmt0_swa` | +8.98 / 1 | +41.21 / 0.0391903 | +42.77 / 0.0708834 | +43.85 / 0.101614 |
| `gdn_salience_kv_e2e` − `pure_gdn` | +1.27 / 1 | -0.59 / 1 | -1.66 / 1 | -0.29 / 1 |
| `gdn_salience_kv_sup` − `gdn_salience_kv_e2e` | +60.16 / 1.66063e-07 | +60.35 / 7.73296e-07 | +62.40 / 5.75544e-07 | +59.77 / 2.42869e-08 |
| `gdn_salience_kv_sup` − `pure_gdn` | +61.43 / 4.91276e-08 | +59.77 / 4.01389e-07 | +60.74 / 1.26655e-06 | +59.47 / 2.78478e-07 |
| `gdn_salience_kv_sup` − `tmt0_swa_salience_kv_sup` | -1.27 / 1 | +0.68 / 1 | +0.20 / 1 | +0.00 / 1 |
| `gdn_salience_kv_e2e` − `tmt0_global_attn` | -43.26 / 0.0344028 | -44.34 / 0.0281011 | -45.31 / 0.0391903 | -41.99 / 0.0818286 |
| `tmt0_swa_salience_kv_sup` − `tmt0_global_attn` | +18.16 / 1 | +15.33 / 1 | +16.89 / 1 | +17.77 / 1 |

| Contrast | Beyond window Δ / Holm p | Latest of 4 Δ / Holm p | Stale of 4 Δ / Holm p | Latest of 2 Δ / Holm p |
| --- | --- | --- | --- | --- |
| `pure_gdn` − `tmt0_swa` | -0.42 / 1 | -7.08 / 0.50893 | -1.76 / 1 | -3.22 / 1 |
| `gdn_salience_kv_e2e` − `tmt0_swa` | -1.27 / 1 | -6.74 / 0.851603 | -1.42 / 1 | -3.17 / 1 |
| `gdn_salience_kv_sup` − `tmt0_swa` | +59.57 / 4.91144e-08 | +38.82 / 0.000127956 | +1.95 / 1 | +17.92 / 0.00199137 |
| `tmt0_swa_salience_kv_sup` − `tmt0_swa` | +59.28 / 8.66653e-08 | +39.01 / 0.000127956 | +1.76 / 1 | +18.12 / 0.00222871 |
| `tmt0_global_attn` − `tmt0_swa` | +42.61 / 0.0647798 | +23.19 / 0.126328 | +7.67 / 0.296839 | +7.13 / 1 |
| `gdn_salience_kv_e2e` − `pure_gdn` | -0.85 / 1 | +0.34 / 1 | +0.34 / 1 | +0.05 / 1 |
| `gdn_salience_kv_sup` − `gdn_salience_kv_e2e` | +60.84 / 9.18857e-08 | +45.56 / 8.49305e-07 | +3.37 / 1 | +21.09 / 0.000533799 |
| `gdn_salience_kv_sup` − `pure_gdn` | +59.99 / 9.49239e-08 | +45.90 / 7.44521e-07 | +3.71 / 1 | +21.14 / 3.39881e-05 |
| `gdn_salience_kv_sup` − `tmt0_swa_salience_kv_sup` | +0.29 / 1 | -0.20 / 1 | +0.20 / 1 | -0.20 / 1 |
| `gdn_salience_kv_e2e` − `tmt0_global_attn` | -43.88 / 0.0405383 | -29.93 / 0.0317785 | -9.08 / 0.22415 | -10.30 / 0.228158 |
| `tmt0_swa_salience_kv_sup` − `tmt0_global_attn` | +16.67 / 1 | +15.82 / 0.440761 | -5.91 / 1 | +10.99 / 0.126603 |

| Prose contrast | BPB Δ | Raw p | Holm p |
| --- | --- | --- | --- |
| `pure_gdn` − `tmt0_swa` | -0.210302 | 4.80042e-06 | 5.28046e-05 |
| `gdn_salience_kv_e2e` − `tmt0_swa` | -0.095686 | 0.00084686 | 0.00508116 |
| `gdn_salience_kv_sup` − `tmt0_swa` | -0.100560 | 0.000114331 | 0.00102898 |
| `tmt0_swa_salience_kv_sup` − `tmt0_swa` | -0.023350 | 0.11761 | 0.470441 |
| `tmt0_global_attn` − `tmt0_swa` | -0.005450 | 0.687203 | 1 |
| `gdn_salience_kv_e2e` − `pure_gdn` | +0.114616 | 0.000248161 | 0.00198529 |
| `gdn_salience_kv_sup` − `gdn_salience_kv_e2e` | -0.004874 | 0.818448 | 1 |
| `gdn_salience_kv_sup` − `pure_gdn` | +0.109742 | 6.70184e-05 | 0.000670184 |
| `gdn_salience_kv_sup` − `tmt0_swa_salience_kv_sup` | -0.077211 | 0.00131489 | 0.00657444 |
| `gdn_salience_kv_e2e` − `tmt0_global_attn` | -0.090236 | 0.000283221 | 0.00198529 |
| `tmt0_swa_salience_kv_sup` − `tmt0_global_attn` | -0.017900 | 0.299624 | 0.898871 |

## Protocol and verification

Each episode contains 30 value-alphabet tokens, including 12 decoy writes and 12 unbound filler values. Four current target assignments and two stale target assignments share the same write syntax. Target keys remain lexically distinct from decoy keys. The bank may retain two versions of the same key. Revision accuracy measures which value the model reads after an overwrite in the input stream.

The pure GDN, end-to-end GDN bank, SWA, and global attention use the same recall and prose losses. The supervised GDN and supervised SWA banks use the same additional salience and address losses. The two GDN bank arms share the same reader, recurrent depth, and parameter count. Their contrast isolates the added teacher losses in this design. The pure GDN versus bank comparison includes the exchange of one recurrent block for the bank under the matched parameter budget. The supervised SWA bank versus SWA comparison changes the reader and supervision together.

Train, dev, and held-out excerpts came from mutually exclusive Showcase documents. Paragraph and sentence checks operated on normalized UTF-8 bytes. The held-out prose was first read after the single execution lock was acquired. The pairing measures seed variation at fixed text. One held-out document was also used in Wave 43, and both are unseen by Wave 44 training and calibration. The model predicts 257 logits including stop. The two add-0.5 baselines use the 256 raw bytes.

Each trained cell used 2,739,000 forward input bytes, including repeated samples and excluding scored evaluation and streaming bytes. The run used four workers at nice 10 on Host R Ubuntu WSL1 with Python 3.14.4 and MLX CPU 0.32.5. The single locked execution took **1322.29 s (22.04 min)**.

The targeted suite passed 80 tests before freeze and after report generation. It checks 0.0 future-token influence and streaming logit parity below 1e-5 across all six arms. Full-suite verification is deferred to the Linux VPS cross-family audit.

The independent row audit rebuilt all arm summaries and both Holm families byte for byte using the shared Student-t primitives. It separately evaluated the t₇ tail integral, with maximum absolute raw-p difference 9.29e-12, and independently reproduced the smoothed baselines and corpus digests. The freeze-authenticated runtime journal audit produced the same canonical summary.

## Provenance

Base commit `431ee975883915220a5d00706916644236229444`. Freeze commit `7dc84fa88b997c05b842e971e2584a0423ffa17e`. The local history scan returned zero hits for the eight held-out seed literals on existing refs before Wave 44 additions.

The lock, row journal, and summary are in `/var/tmp/tmt-w44-d41-i48-d52-overload-selectivity` on Host R. The seed-11 calibrations, controls, and audit artifacts are in `/var/tmp/tmt-w44-dev.a5JmdN`.

| Artifact | LF SHA-256 |
| --- | --- |
| `controls.json` | `b387e87687dad66435868fb54ba0effcf053ad3255ace5d92d68d0337036de93` |
| `controls-initial.json` | `92a0246e2fe3c4a428d8dba8d123f47781d5c286262e3f766e0fbc9766459215` |
| `dev11.json` | `9eed2f57179a5fca19fb6de89f3aead38ca04d252f12bfe338eb7858131ee6fa` |
| `dev11-initial.json` | `b21d8eb88d83f581364f5f037df268f6209b986d2028ecd2d1dd2d0e9fc27c51` |
| `held_out_w44.lock` | `e7a749a812a361e118ecbbf46a8e1700fcdbaec520fde87a7de51cdd6f5daee9` |
| `held_out.rows.jsonl` | `df48a4313e7395b000b50d503e033c1174cd32ec3c874676dea092d9f3eef4c5` |
| `held_out.json` | `56fb9991cb1d92ae1d94f1025330bff9e5ba088dd94278cf9f44a3bcd05e3002` |
| `held-run.log` | `f4f846c85a075fd0880a849fea9017cf54b682b5169d4d3ccadaf573bed3b8b6` |
| `tmt-w44-independent.py` | `50c0da695f5a708781be412ee4285c2359daf8158db7ebaf570583d55427cae5` |
| `tmt-w44-report.py` | `bb26e91e607d4a8fae0264b0728178fd8715036fedba975d0544e469de340522` |
| `independent_audit.json` | `0fe077d7535d96bcb49e4f1e4dcb8ab9561ef9e89d321935dce33f2369d4aa44` |
| `rebuilt_summary.json` | `8f3fffbd59dacfe364ffbd0cb3a18e810f4a9426d8f96b50c4f01ac8897c681e` |
| `runtime_summary.json` | `8f3fffbd59dacfe364ffbd0cb3a18e810f4a9426d8f96b50c4f01ac8897c681e` |
| Training prose corpus | `e0906720962685e9896a0425a14d6d96cd0f33f18bb80575865964dbab8d46f6` |
| Dev prose corpus | `ac62b272da11857d4c7fa851dcebb66aea0d5b77f5a3da6fccf6b324b675c066` |
| Held-out prose corpus | `838e3107d5324207af0c4d1f57bdf44306f64bb65e48de466038c0a8fc1549ba` |
| `docs/w44-d41-i48-d52-overload-selectivity-prose-prereg.md` | `f78534cdfd957230fceb858b8cac3f9d58562bababc012d55251e239cd552be4` |
| `scripts/run_w44_overload_selectivity.py` | `bf94e8c009bbf0b2815d0ed578467ebeae947389133c0e14c44ced1e0d6d3dcc` |
| `src/tmt/model/w44_overload_selectivity.py` | `7e896446a1f95d9402f4e2ac698ffc3aa1896af93cb2406a8582634c1412a51c` |
| `src/tmt/runtime/w44_overload_selectivity.py` | `6b3ddd3442eb13cd2c33f0379e0099a90b35c4fd0c8f7f8c5a0b2df28ef0fd0b` |
| `test/runtime/test_w44_overload_selectivity.py` | `31ac22e57a622e14ef94c8e8ecca2566355ba391d06cf87222f609918c82daa0` |
