# Wave 54 preregistration · D#41 × I#48 × D#52

Wave 51 reached 89.6% beyond-window recall with the tied residual-adapter head and a sixteen-slot Hadamard Soft-KV bank in a real 1,025-token vocabulary. The Wave 48 Showcase audit found a key-blind positional cue in the fixed lag anchors and stride grid (5,856/6,144, 95.31%). Wave 54 measures the parameter and recall tradeoff after removing that layout. Its base is the 52-topic Showcase commit `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`.

The initial freeze `da81f3610353a3fd0651b8c61bde5dd7a090bc37` acquired its lock and stopped while checking the BPE manifest, before any held-out seed was evaluated. It compared 1,463 scored targets with an erroneous 1,474-target expectation. The earlier diagnostic confirmed that the difference is exactly one unscored boundary input per paragraph. This corrected direct-child freeze uses a new exclusive lock and the same unopened cohort. The original lock and diagnostic remain available for audit.

## Recall and key-blind controls

Each episode contains eight latest bindings for keys A–H, with four keys written once before their latest binding. Every binding uses three byte tokens `K:V`, with values W–Z. Twelve unbound W–Z noise bytes are placed uniformly outside the bindings and final `?K` query. There are no semicolons. The query-key index is 158.

Sample 12 compressed positions without replacement from the 133 admissible coordinates. After sorting, add 2 plus twice the zero-based rank. This is a bijection onto the 12-element subsets of [2, 156] with spacing at least three. Uniformly shuffle the eight keys plus four chosen duplicates across the positions. The earlier occurrence of a duplicated key is stale. The latest values contain each answer exactly twice in a random allocation. Each stale value is uniformly drawn from the three values different from that key's latest. The uniform query is independent of the context. In the balanced generator, first choosing the query, desired answer and revision status and then sampling the context conditionally produces the same one-episode distribution when averaged over the 64 equally weighted cells. Training draws those choices independently.

Use 1,024 evaluation episodes per seed with 16 per queried key × answer × revised-status cell. Lag is query index minus latest value index. The four inclusive bands are In-Window 2–24, Mid 25–64, Far 65–104 and Deep 105–156. Pool the three latter bands by counts for beyond-window recall. On revised cases, count Latest-4 and Stale-4 (four candidates), and Latest-2 (compare the current and stale values). Ties favor the lower value index. Retain exact counts for each band and revised subset. All arms share the evaluation episodes for each seed.

The key-blind control fits on 2,048 generated dev episodes and scores on 4,096 disjoint balanced dev episodes. The colon-position-only predictor reads no values and selects a position-residue reader. An additional fixed-anchor control reads the value at a colon chosen by its ordinal or distance. The full-context family sees all input up to the query marker and also considers counts of latest, stale and unbound value bytes. Select a reader on the fit set for each scope and score it on the independent test set. Require each registered predictor to score at most 30% on all episodes and beyond-window episodes. The query-free context contains exactly two latest values per class, giving a 25% posterior per class when the query key and band are both hidden. Restricting attention to beyond-window outcomes changes the conditional answer distribution. A separate cutoff-optimized full-context predictor uses the modal answer among keys with eligible latest positions on every episode. It receives the cutoff and neither the query key nor per-episode membership. Require its measured beyond-window accuracy to be at most 35%. Report its observed accuracy, conditional Bayes rate and a pigeonhole lower bound on its attainable accuracy. This quantifies the difference between unconditional chance and the conditional scoring baseline.

## Arms and BPE

| Arm | Slots × key dim | Backbone params | Total params | Attention state bytes |
| --- | --- | ---: | ---: | ---: |
| `pure_gdn_untied` | none | 1,334 | 31,087 | 0 |
| `gdn_hard_kv_s8_untied` | 8 × 10 | 1,318 | 31,071 | 848 |
| `gdn_soft_kv_s8_untied` | 8 × 10 | 1,319 | 31,072 | 728 |
| `gdn_soft_kv_s16_untied` | 16 × 16 | 1,739 | 31,492 | 2,168 |
| `gdn_soft_kv_s16_tied_full` | 16 × 16 | 1,739 | 16,117 | 2,168 |
| `gdn_soft_kv_s16_tied_reshead` | 16 × 16 | 1,739 | 17,268 | 2,168 |

All arms use GatedDeltaNet and receive zero auxiliary labels. Pure GDN uses two blocks. The other arms use one block and a causal KV bank. The hard bank uses top-eight admission with 1/1024 rank quantization, a 0.004 per-byte age penalty and later-offer tie breaks. The soft banks use fixed unit-norm Hadamard anchors, a learned softplus temperature initialized at 4, write-gate offset −1.2, 0.25 current-token key weight, occupancy normalization, log-mass bias and a zero null slot. The causal prefix excludes the current offer. The rank-four ResHead applies a residual low-rank adapter to the hidden state, ties the output projection to the embedding, and adds a learned vocabulary bias. Untied heads start from an embedding copy.

The four untied totals span 1.35%, within the 2% budget. The three S16 arms share an identical backbone. S16 adds 420 backbone parameters and changes both capacity and key width (8 × 10 to 16 × 16). The S16-versus-S8 contrast covers that joint change. ResHead uses 45.17% fewer parameters than untied S16.

Fit 768 byte-BPE merges to eight pinned Showcase training documents only. There are 256 byte IDs, boundary/stop ID 256 and merge IDs 257–1024. The synthetic episodes use one byte ID per event and retain their byte lags. Keys, values and the two markers are reserved from BPE merges. Prose uses the trained tokenizer. The dev document is `docs/w38b-i15-d52-kg-2hop-clean.md`. The held-out documents are `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`. The scorer excludes any paragraph with paragraph or sentence overlap against train or dev and requires both documents to contribute. Reset state per paragraph, score from the boundary context through the trailing LF and normalize by raw bytes. The frozen corpus contract is 11 scoring paragraphs, one exclusion, 1,463 scored BPE targets and 1,474 total sequence tokens, including 11 unscored paragraph-boundary inputs. The scoring denominator is 3,374 bytes. Compare to training-only add-0.5 byte unigram and boundary-aware contextual bigram references.

## Training and execution

Use Adam at 0.005, betas 0.9 and 0.999, epsilon 1e-8 and bias correction disabled. Each update samples eight recall episodes and twelve 24-input-token BPE excerpts. Use answer cross-entropy at weight 3 and prose next-token cross-entropy at weight 2.5 with label smoothing 0.1. The recall, prose and evaluation streams use separate seed-derived PRNGs.

Calibrate on seeds 11, 22 and 33, with 900 updates per cell. Non-finite loss or a projected 48-cell wall time above 2,400 seconds blocks freeze. Estimate wall time by greedily scheduling 48 cells across two workers from measured per-arm dev cell times. Record development recall and prose descriptively regardless of level, and audit all untrained cells descriptively.

The held-out seeds are 9992001, 9992012, 9992023, 9992034, 9992045, 9992056, 9992067 and 9992078. Run once after the freeze using Host R WSL1, `/root/tmt-venv-cpu/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, the native clone's `src` on `PYTHONPATH`, single-thread BLAS settings, `nice -n 10` and `--workers 2`. Enforce a 2,400-second wall cap. The mode-0700 held-out directory is `/var/tmp/tmt-w54-d41-i48-d52-bpe-reshead-zero-pos-cue-allcolon-r2`. Acquire, sync and retain the exclusive mode-0600 lock before opening held-out prose or generating held-out episodes. Journal and sync each validated row and terminal metadata. Publish canonical JSON once and verify the journal independently.

Require exact 0.0 future-token influence in float32 and float64 at initialization and under parameter perturbation (Gaussian σ = 0.5). The float64 sequence/stream check requires exact agreement. The float32 tolerances are 1e-5 at initialization and 1e-4 under perturbation. Exercise the restrictive umask fixture as an unprivileged user. The evidence audit verifies a real direct-child freeze adding exactly five files and independently recomputes corpus hashes, manifests, counts, training-only baselines and BPE metadata from pinned Git blobs. It rejects malformed journal rows and terminal records with `JournalError`. The sixth file is the report and is committed after the held-out run.

## Statistical comparisons

Use paired two-sided Student t with eight seeds (df = 7). Analyze four band rates, pooled beyond-window recall, Latest-4, Stale-4 and Latest-2 in one 72-test Holm family. Correct prose BPB separately across nine tests. Contrasts are left minus right. Paired p-values use Gauss?Legendre tail integration. The independent audit uses Simpson integration and verifies raw and Holm-adjusted p-values within 1e-12.

| Left | Right |
| --- | --- |
| S16 untied | Hard S8 |
| S16 untied | Soft S8 |
| Soft S8 | Hard S8 |
| S16 untied | Pure GDN |
| Soft S8 | Pure GDN |
| ResHead | S16 untied |
| ResHead | Full tied S16 |
| Full tied S16 | S16 untied |
| ResHead | Hard S8 |

The capacity/width criterion requires S16 untied beyond-window recall of at least 60%, positive beyond-window effects with Holm p < 0.05 against both S8 banks, lower Stale-4 rates than both S8 banks, at least 0.50 BPB gain over unigram and a strict bigram gain. For ResHead, report whether mean recall trails either other S16 head by at most five percentage points and whether its prose is non-inferior to full tying at a +0.05 BPB margin using the upper endpoint of a two-sided 90% paired interval. Count each seed below 40% beyond-window recall as a collapse. Also report per-arm joint passes using 60% recall and the same prose thresholds. Report all raw and adjusted p-values, seed variation and paired results. Treat comparisons to earlier waves as descriptive across generators.

## Development evidence

| Reader | All episodes | Beyond-window |
| --- | ---: | ---: |
| Colon positions only | 1,018/4,096 (24.85%) | 790/3,231 (24.45%) |
| Position then value | 1,004/4,096 (24.51%) | 897/3,231 (27.76%) |
| Context minus query key, fitted family | 1,018/4,096 (24.85%) | 897/3,231 (27.76%) |
| Context minus query key, optimized for the cutoff | 999/4,096 (24.39%) | 998/3,231 (30.89%) |

The fitted full-context reader meets its 30% ceiling at 27.76%. The cutoff-optimized reader meets its 35% ceiling at 30.89%. Filtering on `lag > 24` mechanically increases the chance baseline by restricting the eligible latest bindings. Its conditional Bayes estimate is 31.68% on the same sampled contexts. For a context with K latest bindings beyond the cutoff, the most frequent eligible value has at least ceil(K/4) occurrences. A uniform query puts weight K/8 on qualifying from that context. Therefore the best conditional predictor has accuracy at least E[ceil(K/4)] / E[K]. An exact count over the compressed order statistic and the multiset of four single and four double keys yields a 31.32% lower bound for these layouts, regardless of how the four values are allocated. The holdout remains informative about recall and the heads under uniform query generation. Interpret subgroup scores against the measured cutoff baseline as well as the unconditioned 25% chance rate.

## Development calibration results

All 18 cells completed 900 updates with finite loss in 720.34 s. The two-worker projection for the 48 held-out cells was 1881.61 s against the 2,400 s cap. Maximum untrained dev recall in a band or beyond-window was 33.33%. Weak dev recall remains descriptive.

| Arm | Seed 11 Beyond | Seed 22 Beyond | Seed 33 Beyond | Mean Beyond | Dev BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 26.19% | 27.14% | 24.26% | 25.86% | 3.7321 |
| `gdn_hard_kv_s8_untied` | 25.94% | 26.25% | 24.01% | 25.40% | 3.6684 |
| `gdn_soft_kv_s8_untied` | 24.60% | 25.99% | 24.63% | 25.08% | 3.6467 |
| `gdn_soft_kv_s16_untied` | 28.87% | 25.10% | 22.78% | 25.58% | 3.5916 |
| `gdn_soft_kv_s16_tied_full` | 24.85% | 23.82% | 23.28% | 23.98% | 3.5679 |
| `gdn_soft_kv_s16_tied_reshead` | 100.00% | 25.74% | 22.66% | 49.47% | 3.5306 |

The corrected freeze reuses the 18 calibration cells and adds a deterministic cutoff-control record and explicit BPE target/input counts to the development evidence. Training settings and development measurements are identical.

| WSL test account | umask | Outcome |
| --- | --- | --- |
| root | `0077` | 210 passed in 163.71s (0:02:43) |
| root | `0022` | 210 passed in 103.55s (0:01:43) |
| unpriv | `0077` | 210 passed in 241.38s (0:04:01) |
| unpriv | `0022` | 210 passed in 154.90s (0:02:34) |

The restrictive 0177 and 0277 permission cases passed under the unprivileged account.

- Controls LF SHA-256 `a28245b813a38e86a5d1b0d53dbd2f5b8be0df30d124aa2a721caeca425507e3`
- Dev LF SHA-256 `1edcaf82475d128ab264e81c1e7ec00c8902528d44990aefac4b605af85c2b9d`
- Key-blind LF SHA-256 `6aa60bfa1d9cf9f3631bf5dc88df7b047317f41e71eb72001cdc18ed5620b7f4`
