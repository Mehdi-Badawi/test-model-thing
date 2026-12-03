# Wave 48 preregistration · D#41 × I#48 × D#52

Wave 48 starts from Showcase `5b68ae13602e2ac337f71461ed7f3b8e40486727`. The Wave 46 audit flagged the use of `:` for target writes and `;` for decoys as an input-side role cue even after unifying the key alphabet. Wave 48 tests whether stabilized, label-free soft KV improves recall under overwrite contention when every binding has the same syntax and every key can be queried. The experiment also measures predictive performance on held-out prose.

## Recall and overwrite task

Each episode is 177 bytes. All eight keys A–H have an initial binding, and four of them receive a later binding with a different W/X/Y/Z value. All twelve bindings use exactly `K:V`. Twelve additional W/X/Y/Z noise bytes occur outside the binding spans. The other context bytes are sampled from lowercase letters and punctuation excluding colons and semicolons. The stream ends in `?K`, where K is the queried key. The initial and revised writes of different keys may interleave. Each key has probability 1/8 of being queried. The colon identifies a binding, and it carries no label for query relevance or whether a write is stale. Repetition and context order remain available to identify revisions. An ideal eight-slot in-place bank can represent all eight latest values, for a 100% theoretical ceiling.

Use 128 four-choice probes per seed per lag, with two probes per key × answer × revised-status cell at each lag. Lag is the byte distance from the latest queried value to the final query key. Evaluate at 16, 48, 80 and 128 bytes. Beyond-window recall is the mean at 48, 80 and 128. Pool all revised probes across lags for latest-of-four, stale-of-four and latest-of-two. Chance is 25% for four choices and 50% for two, with ties favoring the lower value index. Training uses two episodes per lag per update, with lag jitter of ±4, ±8, ±8 and ±8 respectively. Answer and revised status are sampled independently during training. Training and evaluation use separate seed-derived PRNG streams.

## Arms and training

| Arm | Backbone trainable parameters | Total trainable parameters | Attention/KV bytes | Auxiliary labels |
| --- | ---: | ---: | ---: | --- |
| `pure_gdn` | 2572 | 15213 | 0 | 0 |
| `tmt0_global_attn` | 2545 | 15186 | 20580 | 0 |
| `gdn_salience_kv_e2e` | 2594 | 15235 | 888 | 0 |
| `gdn_soft_kv_e2e` | 2594 | 15235 | 768 | 0 |
| `gdn_soft_kv_e2e_ortho` | 2595 | 15236 | 768 | 0 |
| `gdn_salience_kv_sup_inplace` | 2594 | 15235 | 888 | Training only |

The parameter spread is (maximum − minimum) / minimum and must be at most 2% for backbone and total. Counts include the stabilized arm's single trainable `log_temperature` scalar and the global reader's scalar output scale. Attention/KV bytes are the peak persistent attention arrays over 256 streamed prose bytes.

All arms optimize answer cross-entropy with weight 1 and prose next-byte cross-entropy with weight 2.5. The supervised in-place arm adds two auxiliary losses with weight 1 each. Address cross-entropy identifies the queried latest write among the twelve bindings. Balanced salience BCE labels the eight latest writes positive and the four stale writes plus twelve unbound noise bytes negative. Other byte positions are outside the BCE. Evaluation calls the same forward interfaces for all arms with byte tokens alone.

The readers use the current and two preceding embeddings to represent a potential binding. Global attention is causal. Hard E2E uses append-style top-eight admission, rank quantization at 1/1024 after clipping to ±32, and later-write tie breaks. Supervised in-place matches cosine above 0.80 after admission and otherwise evicts the weakest slot. Hard and global readers apply a 0.004 per-byte age penalty. Soft readers read from the prefix preceding the current offer and use continuous erase/write with occupancy normalization, log-occupancy read bias and a zero null slot. The baseline uses trainable addresses shared with the query projection, temperature 10 and gate offset −3.5. The stabilized arm uses fixed unit-norm H8 rows padded to ten dimensions, softplus temperature initialized to 4 and gate offset −1.2. Both soft arms use a 0.25 current-token key contribution. Neither soft arm uses a slot-balance regularizer.

Use Adam at 0.003, betas 0.9/0.999, epsilon 1e-8 and bias correction disabled. Each update uses eight recall episodes and twelve 48-input-byte prose excerpts. Start calibration at 900 updates and adjust by the measured seed-11 timing if necessary. Freeze a candidate only if it passes the gates below.

## Prose

Read the pinned Showcase blobs. Use the eight training documents enumerated by the runtime and reserve `docs/w38b-i15-d52-kg-2hop-clean.md` for dev. Score held-out prose from `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`. Normalize and filter against train and dev for paragraph and sentence overlap, and require both documents to contribute. Reset state at each paragraph and score from the second byte through LF. Use training-only add-0.5 byte-unigram and contextual byte-bigram references. The held-out set must have 3,363 scored transitions, with reference BPB 4.849528671 and 4.084264981 respectively.

## Freeze and execution gates

Use dev seeds 11, 22 and 33 and fresh held-out seeds `9911001, 9911012, 9911023, 9911034, 9911045, 9911056, 9911067, 9911078, 9911089, 9911100`. Before freeze, evaluate all 78 untrained cells and require every one of the 312 lag rates to be strictly below 45%. Train only seed 11 during calibration. Require at least one dev arm at 60% beyond-window recall and every arm at least 0.50 BPB below the dev unigram and strictly below the dev bigram. The greedy three-worker schedule estimate for the 60 held-out jobs must be in the inclusive interval [900, 1800] seconds. Compute it in registered seed and arm order from each seed-11 cell's measured wall time under three-worker contention.

Test exact zero future influence at both initialization and after adding Gaussian noise of σ = 0.5 to trainable parameters, across all arms and three seeds. Require a strict streaming/sequence maximum error below 1e-5 at initialization, and error at most 1e-5 + 2e-6 × max absolute logit after perturbation. Verify all frozen block carry and trace buffers remain identically zero through three optimizer updates.

Run on Host R WSL1 with `/root/tmt-venv-cpu/bin/python`, three workers, and nice 10. Run targeted tests under umasks 0077 and 0022 before and after held-out. Commit the protocol and runner before the single held-out invocation. Acquire the private execution lock with O_EXCL and O_NOFOLLOW under a mode-0700 root and use mode 0600 on the lock. Sync the lock and its directory before reading held-out prose. Sync each of 60 cell rows and the terminal metadata record to a bounded JSONL journal. Independently reconstruct the published payload and recompute Student-t tails and Holm adjustments. Leave operational artifacts outside Git.

## Contrasts and decisions

Use paired two-sided Student t across ten seeds, df = 9 and α = 0.05. Use Holm families of m = 72 for nine contrasts × eight recall metrics and m = 9 for nine prose BPB contrasts. Each contrast below is left minus right. Report raw and adjusted p-values for every test.

| Left arm | Right arm |
| --- | --- |
| `gdn_soft_kv_e2e_ortho` | `gdn_salience_kv_e2e` |
| `gdn_soft_kv_e2e_ortho` | `gdn_soft_kv_e2e` |
| `gdn_soft_kv_e2e` | `gdn_salience_kv_e2e` |
| `gdn_salience_kv_e2e` | `pure_gdn` |
| `gdn_soft_kv_e2e` | `pure_gdn` |
| `tmt0_global_attn` | `pure_gdn` |
| `gdn_soft_kv_e2e_ortho` | `tmt0_global_attn` |
| `gdn_salience_kv_sup_inplace` | `gdn_soft_kv_e2e_ortho` |
| `gdn_salience_kv_sup_inplace` | `gdn_salience_kv_e2e` |

A decisive barrier break requires stabilized mean beyond-window recall of at least 60%, a positive difference against hard E2E and Holm p < 0.05 for that contrast. Report a joint pass for any arm with at least 60% mean beyond-window recall, at least 0.50 BPB gain over the held-out unigram and a strict bigram gain. Use a descriptive variance-reduction criterion of at least 25% lower beyond-window sample variance than the same-cohort soft baseline. Report SDs and ranges with the ten-seed sampling caveat. The stabilized contrast estimates the combined effect of fixed anchors, temperature and gate offset.

## Frozen evidence

The ten seeds had zero hits in reachable Git history before the Wave 48 additions and zero hits in the Swarm board at `35c3b5583af1af209f53e0aef188ddef6ff6520c`. Cohort provenance clean = true. Wave 46 reference code was inspected at `1129e32cef34822ea29912ef389b254753b54b42`.

The 900-update candidate passed the dev recall and prose gates and exceeded the runtime cap with a 2,723.65 s estimate. Following the timing adjustment, the 550-update candidate passed all gates. Its estimate was 1,713.16 s. Global attention attained 61.98% beyond-window recall, and the smallest unigram and bigram gains among the six arms were 1.031447 and 0.265989 BPB, respectively. The frozen update count is 550. The highest untrained lag count was 35.16%.

Controls LF SHA-256 `674f6cb843e2bcf81312d34b2d1f2b33ef2e919ffe25c8f02e2cc2185cb92386`

Dev LF SHA-256 `41d43bfc39a001b2ca55591c86e5498c516739e7137ed2889fe7d9aee9d2dce7`
