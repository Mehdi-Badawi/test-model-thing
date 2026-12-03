# Wave 43 preregistration · D#41 × I#48 × D#52

Wave 42 found 100% recall at all four lags for GDN with SalienceKV and 63.1% less attention/KV state than SWA with SalienceKV. The prose results in Waves 41 and 42 motivated a separate language-modeling gate. Wave 43 tests whether these budget-matched stacks can retrieve beyond the local window while beating a byte unigram on unseen technical prose.

## Base and splits

- Pinned Showcase base `431ee975883915220a5d00706916644236229444`. The freeze adds five Wave 43 files. The report adds the sixth.
- `DEV_SEEDS = (11, 22, 33)`. Seed 11 is the trained calibration seed. `HELDOUT_SEEDS = (8437001, 8437012, 8437023, 8437034, 8437045, 8437056, 8437067, 8437078)`. Untrained controls use both full cohorts.
- Recall uses independent Python `random.Random` streams with labels `w43:recall-train:{seed}` and `w43:recall-eval:{seed}`. Training prose uses `w43:prose-train:{seed}`. MLX initialization uses the arm's cohort seed. Streams are paired across arms.
- Training uses eight pinned blobs under `docs/`. They are `w26-d51-diffusion-blocks-recurrent.md`, `w27-d51-unequal-blocks-hnet.md`, `w28-d41-decoupled-tied-head.md`, `w29-i48-d52-content-addressed-kv-swa.md`, `w30-d52-salience-kv-overload-multibind.md`, `w31-d41-partial-vocab-high-power.md`, `w33-d52-nonadjacent-layout-generalization.md`, and `w36-d49-hard-span-kv-starvation.md`. Development uses `docs/w38b-i15-d52-kg-2hop-clean.md`. Held-out scoring uses `docs/w39-d41-bpe-long-horizon-tying.md`, opened only after acquiring the held-out lock.
- For each blob remove triple-backtick fenced blocks, split on blank lines, retain paragraphs starting with an alphabetic character, replace Markdown links with their labels, remove backticks and double asterisks, and collapse internal whitespace. Retain records of at least 64 characters ending in `.`, `!`, or `?`. Preserve case and punctuation for scoring. Check sentence disjointness after splitting on whitespace following sentence punctuation and case-folding. After the lock, exclude any held-out record sharing a sentence with either earlier split and report how many were excluded. The experiment measures transfer between fixed English technical prose documents.

## Architectures

All six are 257-way byte models (0–255 raw bytes, 256 stop), with `DIM = 24`, `EMBEDDING_SCALE = 0.2`, a shared input embedding within each arm, a final layer norm and an untied biased linear byte head. The recurrent input is the current embedding plus `PREVIOUS_WEIGHT = 0.5` times the preceding embedding, zero at reset. TMT0 uses the Wave 41 diagonal recurrent update. GDN uses the Wave 41 one-head gated delta recurrence with L2-normalized queries and keys, `GDN_RANK = 6` and `SPREAD = 128` across both recurrence types. Both GDN arms use a zero-initialized trainable FFN output bias on their first block. All widths and counts are frozen.

| Arm | Recurrent blocks | Attention and cache | Backbone parameters | Total trainable parameters |
| --- | --- | --- | ---: | ---: |
| `pure_gdn` | 2 GDN, rank 6 | None | 2572 | 15213 |
| `gdn_salience_kv` | 1 GDN, rank 6 | SalienceKV only. Offer at lag 1 | 2594 | 15235 |
| `tmt0_swa` | 2 TMT0 | Causal SWA, `WINDOW = 32` including current | 2544 | 15185 |
| `tmt0_swa_salience_kv` | 2 TMT0 | Causal SWA and SalienceKV. Offer at lag 32 | 2592 | 15233 |
| `tmt0_global_attn` | 2 TMT0 | Full causal softmax attention, including current | 2544 | 15185 |
| `tmt0_linear_attn_salience_kv` | 2 TMT0 | Causal linear attention and SalienceKV. Offer at lag 32 | 2592 | 15233 |

The backbone consists of all recurrent blocks and any attention or bank. Preflight and journal verification both enforce `MAX_PARAM_SPREAD = 0.02` separately for backbone and total trainable counts, using (maximum − minimum) / minimum. The rank and width stay fixed. Adding a bank to GDN replaces one recurrent block to meet that budget, so this is a comparison of budget-matched stacks.

Queries, keys and values use normalized lexical embeddings. Keys sum a projection of the current embedding and a projection of the previous embedding. The `KEY_DIM = 10` query, two key, value and readout projections are bias-free. Softmax uses dot products divided by sqrt(10). Linear attention uses the inclusive prefix sums of feature-key outer products with values and of feature keys, with the ELU+1 feature map and a `1e-6` denominator floor. Its bank contributes gated kernel similarities to those sums.

There are `SLOTS = 16` in every SalienceKV arm. The score sums bias-free current and previous scalar projections. Wave 41's causal top-16 selection operates in `BANK_CHUNK = 32` using score clipping to [−32, 32] and rounding score × 1024 for rankings with older offers winning ties. Reads use unquantized sigmoid gates. The GDN bank uses a zero-valued null read before the first offer. The SWA bank reads expired offers alongside local attention, using log-sigmoid bias for bank slots. Pure GDN keeps recurrent state and zero bytes of attention/KV state.

## Recall and training objective

The task adapts Wave 29's adjacent key/value records, Wave 30's learned salience and Wave 36's answer-focused span probes. Each episode is 149 raw bytes with final query index `QUERY = 148`. Begin with independently sampled filler from `b'abcdefghijklnopqrstuv .,:;'`. Randomly assign the four values `b'WXYZ'` bijectively to the four keys `b'JKLM'`, shuffle the record order independently, and write the four adjacent key/value records with the values three positions apart (`SUPPORT_STRIDE = 3`). Shift the record group so the queried value occurs exactly the required lag before the final key. The marker `?` immediately precedes that key. No key, value or query marker occurs in filler, and all four values appear in the prefix. Only the raw bytes enter inference. A uniform independent four-choice guess has 25% expected recall.

Evaluation lags are `LAGS = (16, 48, 80, 128)`. Training uses a discrete uniform offset ±`TRAIN_JITTER = (4, 8, 8, 8)` around those nominal lags respectively. Each update starts with two visits to every nominal lag, rotates the two answer IDs between 0/1 and 2/3 on alternating updates, then shuffles the eight examples. Evaluation uses 128 probes per lag and seed, with exactly 32 of each target and shuffle within lag, in batches of 16.

Every arm trains for 1400 Adam updates with learning rate 0.003, betas (0.9, 0.999), epsilon 1e-8, and bias correction off. Each update contains 8 recall episodes and 12 prose excerpts. Sample training prose paragraphs uniformly with replacement and then choose a uniform contiguous 49-byte excerpt within each paragraph including its newline. The 48 transitions predict the next byte. The objective sums four losses.

1. `QUERY_WEIGHT = 1.0`. Mean four-choice answer cross-entropy at the final synthetic query, using the four value logits.
2. `PROSE_WEIGHT = 2.5`. Mean full-vocabulary next-byte cross-entropy across the 12 × 48 training-prose transitions.
3. `ADDRESS_WEIGHT = 1.0` for arms with an attention module. Mean cross-entropy over the four support positions, targeting the matching key. Scores use the same scaled dot product as softmax or log of ELU+1 kernel similarity with a `1e-6` floor for linear attention. This auxiliary applies to all four positions regardless of cache or window reach.
4. `SALIENCE_WEIGHT = 1.0` for the bank arms. Equal-weight mean binary logistic loss for the four value positions (positives) and all other synthetic positions (negatives).

Auxiliary labels are available only in training. They supervise address matching and writes alongside the answer loss. The design compares each mechanism with its applicable training supervision.

## Pre-freeze gates

On Host R WSL1 Ubuntu, use `/root/tmt-venv-cpu/bin/python` with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD/src"`, `OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1` in a native WSL checkout. Use only `test/runtime/test_w43_gdn_kv_prose.py` on Host R. Full-suite verification is deferred to a native Linux VPS cross-family audit.

- At least one trained arm must achieve `MIN_TRAINED_RECALL = 0.8` at every lag in `GATE_LAGS = (48, 80, 128)` on dev seed 11.
- All six trained arms must achieve `MIN_PROSE_GAIN = 0.5` BPB below the dev smoothed unigram. Fit both unigram frequencies and bigram transition counts on training records only with `SMOOTHING = 0.5` per raw byte. The unigram denominator is total training bytes plus 128. Each bigram denominator is the corresponding predecessor's outgoing count plus 128. Include each training record's newline and omit cross-record transitions. Both baselines score precisely the same byte positions as the models.
- Every untrained arm must score strictly below `MAX_CONTROL_RECALL = 0.45` at every registered lag on all three dev and eight held-out recall seeds. The pre-freeze controls-only command uses the same raw-byte recall inputs and initialization as the full run and leaves held-out prose sealed. Repeat the controls in the locked held-out execution.
- With `nice -n 10` and four workers, projected held-out wall time must be in `[900, 1800]` seconds. Repeat the six measured seed 11 dev cell durations eight times in submission order, assigning each job to the earliest-available simulated worker. Use the longest worker time as the estimate.
- Pass the targeted tests before committing. Tests check exact `0.0` future-byte influence, step parity, both parameter spreads, artifact path and directory durability guards, and journal validation.

Seed 11 took 223.88 s in the pre-freeze calibration, projecting 1444.19 s with four workers. The smoothed dev unigram and bigram scored 4.812775249 and 4.047317753 BPB respectively over 3444 transitions. The calibration used the registered models, sampling and objective before the final journal and publication validation changes.

| Arm | Dev @48 / @80 / @128 | Dev prose BPB | Gain vs dev unigram |
| --- | --- | ---: | ---: |
| `pure_gdn` | 23.44% / 26.56% / 32.03% | 3.506799 | 1.305976 |
| `gdn_salience_kv` | 100% / 100% / 100% | 3.714749 | 1.098026 |
| `tmt0_swa` | 24.22% / 26.56% / 28.12% | 3.795279 | 1.017497 |
| `tmt0_swa_salience_kv` | 100% / 100% / 100% | 3.743547 | 1.069229 |
| `tmt0_global_attn` | 100% / 100% / 100% | 3.768303 | 1.044472 |
| `tmt0_linear_attn_salience_kv` | 100% / 100% / 100% | 3.733243 | 1.079533 |

The control maximum was 33.59% on dev and 35.94% on the held-out recall seeds, across 18 and 48 seed–arm cells respectively. The prior local-ref history scan found zero hits for the eight held-out seed literals in `docs`, `scripts`, `src`, and `test`. The LF SHA-256 digests are `a0dcad14329bb02abef4c5b302fff7466680dcf1584b16703db1c0586165ed30` for calibration and `75d78c12f9a47e7b3ff68e936c5e429a25666374c5d61b801a416afca118dbbb` for controls.

## One held-out execution and analysis

Require the exact clean five-file freeze as a direct child of the pinned base. Launch one execution with `--mode held_out --workers 4` and `nice -n 10` behind the exclusive, durable lock `/var/tmp/tmt-w43-d41-i48-gdn-kv-vs-swa-prose/held_out_w43.lock`. Create the root with mode `0o700` if absent. An existing root must be an owner-controlled directory with no symlink and no group or world write bits. Append and fsync one row per completed seed/arm cell to `held_out.rows.jsonl`. Validate the integer counts and stored rates against the ratio or its exact IEEE-754 float32 rounding (`RATE_TOLERANCE = 1e-9` on the ratio). Require all 48 unique cells and verify their parameter spreads before publishing `held_out.json` by exclusive sibling staging, hard-link publication and directory fsync. Raw, resolved and staging path lengths have a 4095-byte limit, with 255-byte components.

Recall is the seed mean of correct / total at each lag. Prose BPB is the mean across seeds of each arm's summed negative log-likelihood in nats divided by its scored bytes and log(2). Reset each prose paragraph and score all bytes after the first, including the final newline. Stream `STREAM_BYTES = 256` from the newline-joined held-out paragraphs, warm up with one byte and fresh state, and time token steps with evaluated logits and state. Report pooled tokens divided by summed per-cell seconds under four-worker scheduling. Report maximum logical attention/KV state bytes, including the previous projection input and all persistent cache arrays, and separately report recurrent state bytes. Memory excludes transient workspaces and allocator overhead.

For each metric use the following ten paired contrasts in order, taking the first arm minus the second.

1. `pure_gdn` − `tmt0_swa`
2. `gdn_salience_kv` − `tmt0_swa`
3. `tmt0_swa_salience_kv` − `tmt0_swa`
4. `tmt0_global_attn` − `tmt0_swa`
5. `tmt0_linear_attn_salience_kv` − `tmt0_swa`
6. `gdn_salience_kv` − `pure_gdn`
7. `gdn_salience_kv` − `tmt0_swa_salience_kv`
8. `tmt0_swa_salience_kv` − `tmt0_global_attn`
9. `gdn_salience_kv` − `tmt0_global_attn`
10. `gdn_salience_kv` − `tmt0_linear_attn_salience_kv`

Two-sided paired Student-t tests use the eight seeds (df = 7) and `ALPHA = 0.05`. Holm–Bonferroni adjusts one family of 40 recall tests (lag-major order 16, 48, 80, 128) and one family of ten prose BPB tests. Zero-variance differences use p = 1 for zero mean and p = 0 for nonzero mean. Stream throughput and memory are descriptive. Report which arms jointly reach 80% mean recall at each of @48, @80, and @128 and beat the held-out unigram by at least 0.50 BPB. Report the held-out bigram, untrained controls, and paired estimates.
