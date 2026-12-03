# Wave 45 preregistration · D#41 × I#48 × D#52

The base is `431ee975883915220a5d00706916644236229444` on `origin/mehdi/research-showcase`. The freeze adds this document, one model module, one runtime module, one launcher, and one targeted test module. The results report is a separate additive commit. Wave 44 (`6eeeed58`) reported 28.47% four-choice stale selection for its supervised GDN bank and 24.87% beyond-window recall for the hard end-to-end bank.

## Arms and training

| Arm | Recurrent blocks | Reader | Auxiliary labels |
| --- | --- | --- | --- |
| `pure_gdn` | 2 GDN | None | 0 |
| `tmt0_global_attn` | 2 TMT-0 | Causal global attention | 0 |
| `gdn_salience_kv_e2e` | 1 GDN | Hard append SalienceKV, 8 slots | 0 |
| `gdn_soft_kv_e2e` | 1 GDN | Soft erase+write KV, 8 slots | 0 |
| `gdn_salience_kv_sup_append` | 1 GDN | Hard append SalienceKV, 8 slots | Salience and address |
| `gdn_salience_kv_sup_inplace` | 1 GDN | Hard in-place SalienceKV, 8 slots | Salience and address |

All arms use weight 1 for four-choice recall CE and 2.5 for next-byte prose CE. The supervised arms share seeds, parameters, initialization, samples, label definitions and loss weights (1 each). Address CE identifies the queried latest assignment among all 18 assignments. Balanced salience BCE labels the four current target writes positive and every other position negative, including stale writes. The hard end-to-end arm shares the supervised append architecture and receives the two common CE losses. Total and backbone budgets are each capped at 2% spread, measured as (maximum − minimum) / minimum. Each bank exchanges one GDN block for a reader relative to pure GDN.

The hard bank offers the previous token on every step and quantizes learned salience for ranking (1/1024 increments, clipped to ±32 before quantization). An offer outranking the weakest slot passes admission. Equal rank favors newer offers. Append removes the weakest slot. In-place compares an admitted offer's normalized projected key with valid keys, selects the highest cosine (ties favor newer), and updates that key, value, salience, and timestamp if cosine is strictly greater than 0.80. Otherwise it removes the weakest slot. The similarity rule can alias different keys and can miss a revision if a write is rejected or its projected key moves. It replaces one matched slot per admitted offer. The hard banks and global attention use a 0.004 per-byte age penalty; hard banks additionally weight reads by learned salience.

The soft write and stored key is the previous-token projection plus 0.25 times the current-token projection. This keeps both projections trainable while reducing the effect that a changed value can have on the address. The soft bank computes a temperature-10 softmax of cosine similarities between the projected write key and eight learned slot addresses. The addresses are eight normalized columns shared with the query projection. This keeps parameter count equal across all four banks. The sigmoid gate has a fixed −3.5 logit offset. The product of gate and slot probability gives the erase/write fraction per slot. Each update interpolates the previous slot and the new key, value and unit mass with complementary weights. The reader uses occupancy-normalized keys and values, a log-occupancy bias and a zero-valued null option. The soft reader uses the state before the current offer, so retrieval sees through the previous token. The learned write anchors are static within a forward pass and the stored read keys and values evolve with the prefix. Soft writes and reads are differentiable through time. The soft arm receives zero salience or address teacher labels. Its addressing, erase dynamics and read bias change together relative to the hard arm. The fixed logical state cap is 1,024 bytes.

## Episodes and prose

Each 177-byte episode uses four targets (A–D), twelve distinct decoy keys (E–P), two genuine target revisions, and twelve unbound value distractors. All 18 writes share syntax and the W/X/Y/Z value alphabet. There are exactly 30 value tokens. The target and decoy key alphabets differ and current target writes form a local cluster. Each lag measures a query against the latest value. Use 128 balanced four-choice probes per seed at each lag (16, 48, 80, 128). Chance is 25%. The last three lags form the beyond-window mean. Pool revised-key probes across lags for latest of four, stale of four, and latest of two (50% chance). Break logit ties by the lower value index. Train with ±4, ±8, ±8, ±8 lag jitter. Train and evaluation PRNG streams are separate.

Read prose from pinned base Git blobs. Training uses the eight documents listed in the runtime. Development uses `docs/w38b-i15-d52-kg-2hop-clean.md`. Held-out uses two distinct documents, `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`. Source documents are disjoint across splits. Extract normalized UTF-8 narrative paragraphs of at least 64 bytes and reject normalized paragraph or exact sentence overlap with training and development. Score after the first byte through terminating LF with fresh state per paragraph. Fit add-0.5 unigram and contextual bigram references on training bytes only. The held-out documents may be opened only after acquiring the exclusive single-use lock at `/var/tmp/tmt-w45-d41-i48-d52-inplace-soft-e2e/held_out_w45.lock`.

## Gates and estimands

Dev seeds are 11, 22 and 33. Run untrained controls across all six arms and all eleven seeds before any optimizer update. Each of the 264 seed–arm–lag counts must give strictly less than 45% accuracy. Training calibration uses seed 11 alone. All arms must beat the dev unigram by at least 0.50 BPB and score below the dev bigram. At least one arm must reach 60% beyond-window recall. Target 20–25 minutes for four workers at nice 10 on Host R WSL1. Report the same joint held-out thresholds per arm. Check zero future-token influence and streaming logit parity below 1e-5. Peak attention/KV and recurrent bytes count separate persistent array trees over a 256-byte prose prefix. Pooled tok/s divides all streamed bytes by summed per-cell streaming seconds and is descriptive.

The held-out seeds are 9551001, 9551012, 9551023, 9551034, 9551045, 9551056, 9551067, and 9551078. The execution journals one row per arm and seed and has no restart after lock acquisition. Report the effects of all registered contrasts, regardless of ceiling or floor. Two-sided seed-paired Student-t tests (df 7, α = 0.05) use a Holm family of 72 recall comparisons across the eight recall metrics and a second family of nine prose BPB comparisons.

| First arm | Second arm |
| --- | --- |
| `gdn_salience_kv_sup_inplace` | `gdn_salience_kv_sup_append` |
| `gdn_soft_kv_e2e` | `gdn_salience_kv_e2e` |
| `gdn_salience_kv_e2e` | `pure_gdn` |
| `gdn_soft_kv_e2e` | `pure_gdn` |
| `gdn_salience_kv_sup_append` | `gdn_salience_kv_e2e` |
| `gdn_salience_kv_sup_inplace` | `gdn_soft_kv_e2e` |
| `tmt0_global_attn` | `pure_gdn` |
| `gdn_soft_kv_e2e` | `tmt0_global_attn` |
| `gdn_salience_kv_sup_inplace` | `tmt0_global_attn` |

For A, literal elimination requires zero stale selections. A directional improvement is a Holm-significant decrease versus matched append, accompanied by an increase in latest-of-four and at least 60% beyond-window recall. For B, a directional break requires mean beyond-window recall above both chance and the Wave 44 historical 24.87% rate, with a Holm-significant improvement over the paired hard end-to-end arm. Interpret the historical rates descriptively. The paired tests hold the prose text and task generator fixed and capture seed variation.

## Freeze evidence

The initial seed-11 run used equal weights on the previous-token and current-token soft key projections. The final calibration reduces the current-token contribution and uses stable physical slots for in-place replacement. The first run is exploratory. Only the final calibration supplies freeze gates.

The optimizer is Adam, learning rate 0.003, betas 0.9/0.999, epsilon 1e-8, bias correction off. Use eight recall episodes and twelve 48-input-byte prose excerpts per update.

The frozen run uses 1,375 updates per cell.

Controls LF SHA-256 `0bf7d60c8606d15f7fcd1d44c6b6519f754b9712d7d1fe1fef4a03d95205341a`

Dev LF SHA-256 `174031796d4ff55f143379ccf89daa6e864c1654d07cd9c31582a2bc5677291c`
