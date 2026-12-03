# Wave 42 preregistration · D#41 × I#48 × D#52

Wave 41 found that pure GDN beat plain SWA on unseen prose BPB and that SWA reduced logical peak attention state by 87.1% versus global attention at 256 streamed bytes. Its six arm means fell short of a convincing recall regime. Wave 42 asks when the local window pays for itself once at least one trained arm can retrieve past that window, and whether a bounded salience bank alongside GDN is sufficient.

## Base and splits

- Pinned Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`. The freeze adds five Wave 42 files. The report adds the sixth.
- `DEV_SEEDS = (11, 22, 33)`. Only seed 11 is required for the pre-freeze gate. `HELDOUT_SEEDS = (7429001, 7429012, 7429023, 7429034, 7429045, 7429056, 7429067, 7429078)`.
- Recall uses independent Python `random.Random` streams with labels `w42:recall-train:{seed}` and `w42:recall-eval:{seed}`. Training prose uses `w42:prose-train:{seed}`. MLX initialization uses the arm's cohort seed. Streams are paired across arms.
- Training and development use the respective fixed Wave 41 text tuples in the runtime. The held-out prose source is the pinned Git blob `a1f64693db246e938c40bcdb194236f4fc7c889d:VISION.md`. Only after acquiring the held-out lock, split the blob on blank lines, retain paragraphs beginning with an alphabetic character and ending in `.`, `!` or `?`, and collapse their internal whitespace. Verify case-insensitive sentence disjointness from both training and development text before scoring. This is a technical-prose transfer measurement on a fixed corpus. The corpus is excluded from development and this preregistration's examples and statistics.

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

Every arm trains for 1400 Adam updates with learning rate 0.003, betas (0.9, 0.999), epsilon 1e-8, and bias correction off. Each update contains 8 recall episodes and 8 prose excerpts. Sample prose sentences uniformly with replacement and then choose a uniform contiguous 33-byte excerpt within each sentence including its newline. The 32 transitions predict the next byte. The losses are:

1. `QUERY_WEIGHT = 1.0`. Mean four-choice answer cross-entropy at the final synthetic query, using the four value logits.
2. `PROSE_WEIGHT = 1.0`. Mean full-vocabulary next-byte cross-entropy across the 8 × 32 training-prose transitions.
3. `ADDRESS_WEIGHT = 1.0` for arms with an attention module. Mean cross-entropy over the four support positions, targeting the matching key. Scores use the same scaled dot product as softmax or log of ELU+1 kernel similarity with a `1e-6` floor for linear attention. This auxiliary applies to all four positions regardless of cache or window reach.
4. `SALIENCE_WEIGHT = 1.0` for the bank arms. Equal-weight mean binary logistic loss for the four value positions (positives) and all other synthetic positions (negatives).

Auxiliary labels are available only in training. They supervise address matching and writes alongside the answer loss. The design compares each mechanism with its applicable training supervision.

## Pre-freeze gates

On Host R WSL1 Ubuntu, use gated venv Python with `PYTHONDONTWRITEBYTECODE=1` and `PYTHONPATH="$PWD/src"`. Use only `test/runtime/test_w42_swa_nondegen.py` on Host R. Full-suite verification is deferred to a native Linux VPS cross-family audit.

- At least one trained arm must achieve `MIN_TRAINED_RECALL = 0.75` or higher at **both** `GATE_LAGS = (48, 80)` on dev seed 11.
- Every untrained arm must score strictly below `MAX_CONTROL_RECALL = 0.45` at every registered lag on dev seed 11.
- With `nice -n 10` and four workers, projected held-out wall time must be in `[900, 1800]` seconds. Repeat the six measured dev cell durations eight times in submission order, assigning each next job to the earliest-available simulated worker. Use the longest worker time as the estimate.
- Keep held-out prose unopened until the lock is acquired after freeze. Check the registered protocol against the code and pass the targeted tests before committing. Tests check exact `0.0` future-byte influence, step parity, both parameter spreads, artifact path and directory durability guards, and journal validation.

The full-budget seed 11 calibration took 186.04 s. Its four-worker list-schedule projection was 1175.54 s (19m 35.54s). All four beyond-window-capable attention stacks reached 100% at both gate lags. The largest untrained cell was 30.47%. Each rate uses 128 probes.

| Arm | Untrained @16 / @48 / @80 / @128 | Trained @16 / @48 / @80 / @128 |
| --- | --- | --- |
| `pure_gdn` | 25.78 / 22.66 / 28.12 / 25.78% | 22.66 / 30.47 / 28.91 / 22.66% |
| `gdn_salience_kv` | 28.91 / 21.09 / 26.56 / 24.22% | 100 / 100 / 100 / 100% |
| `tmt0_swa` | 23.44 / 25.00 / 25.78 / 29.69% | 100 / 21.09 / 20.31 / 21.09% |
| `tmt0_swa_salience_kv` | 27.34 / 21.88 / 25.78 / 30.47% | 100 / 100 / 100 / 100% |
| `tmt0_global_attn` | 22.66 / 25.00 / 21.88 / 28.12% | 100 / 100 / 100 / 100% |
| `tmt0_linear_attn_salience_kv` | 28.91 / 21.09 / 25.00 / 27.34% | 100 / 100 / 100 / 100% |

The calibration JSON LF SHA-256 is `10bed556305ffa4a1aeab9722b0fbd6d5b7bba22f48eb92b4bdf238b2221e9d8`.

## One held-out execution and analysis

Require the exact clean five-file freeze as a direct child of the pinned base. Launch one execution with `--mode held_out --workers 4` and `nice -n 10` behind the exclusive, durable lock `/var/tmp/tmt-w42-d41-i48-why-swa-nondegen-recall/held_out_w42.lock`. Append and fsync one row per completed seed/arm cell to `held_out.rows.jsonl`. Validate the integer counts and stored rates against the ratio or its exact IEEE-754 float32 rounding (`RATE_TOLERANCE = 1e-9` on the ratio). Require all 48 unique cells and verify their parameter spreads before publishing `held_out.json` by exclusive sibling staging, hard-link publication and directory fsync. Raw, resolved and staging path lengths have a 4095-byte limit, with 255-byte components.

Recall is the seed mean of correct / total at each lag. Prose BPB is the mean across seeds of each arm's summed negative log-likelihood in nats divided by its scored bytes and log(2). Reset each prose paragraph and score all bytes after the first, including the final newline. Stream `STREAM_BYTES = 256` from the newline-joined held-out paragraphs, warm up with one byte and fresh state, and time token steps with evaluated logits and state. Report pooled tokens divided by summed per-cell seconds under four-worker scheduling. Report maximum logical attention/KV state bytes, including the previous projection input and all persistent cache arrays, and separately report recurrent state bytes. Memory excludes transient workspaces and allocator overhead.

For each metric use the following eight paired contrasts in order, taking the first arm minus the second:

1. `pure_gdn` − `tmt0_swa`
2. `gdn_salience_kv` − `tmt0_swa`
3. `tmt0_swa_salience_kv` − `tmt0_swa`
4. `tmt0_global_attn` − `tmt0_swa`
5. `tmt0_linear_attn_salience_kv` − `tmt0_swa`
6. `gdn_salience_kv` − `pure_gdn`
7. `gdn_salience_kv` − `tmt0_swa_salience_kv`
8. `tmt0_swa_salience_kv` − `tmt0_global_attn`

Two-sided paired Student-t tests use the eight seeds (df = 7) and `ALPHA = 0.05`. Holm–Bonferroni adjusts one family of 32 recall tests (lag-major order 16, 48, 80, 128) and one family of eight prose BPB tests. Zero-variance differences use p = 1 for zero mean and p = 0 for nonzero mean. Stream throughput and memory are descriptive. Report whether the held-out mean reaches 75% at both 48 and 80 for any arm and discuss the paired estimates and memory trade-offs. A nonsignificant difference does not establish equivalence.
