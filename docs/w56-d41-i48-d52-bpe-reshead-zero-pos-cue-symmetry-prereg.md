# Wave 56 preregistration · D#41 × I#48 × D#52

Wave 54 (`8e9b7377`) reached 100% beyond-window recall on one of eight held-out seeds and 72.14% on another with a tied residual-adapter head (ResHead) and sixteen-slot Hadamard Soft-KV. Six seeds collapsed below 40%. Wave 56 asks whether normalized addressing, a lag curriculum, or their combination makes learning more reliable in the 1,025-token BPE vocabulary. The pinned Showcase base is `a727d0f7bd3fee62075cf13c8da885d647fe8e66`. The final analysis uses eight paired seeds with seven degrees of freedom.

## Exchangeable recall

Each 159-byte episode has eight keys A–H, two latest values per class W–Z, and four uniformly chosen keys with one stale write each. Each stale value is drawn uniformly from the three alternatives to the associated latest value. All twelve writes use the same `K:V` delimiter. Choose twelve compressed coordinates uniformly without replacement and add twice the sorted rank to obtain a uniform set of nonoverlapping triples. Assign the eight singleton key labels and four extra labels to positions by uniform shuffle, with the later write for a duplicated key defining its current value. Place twelve unbound W–Z noise bytes uniformly outside the writes and final `?K` query. The value-to-query lag is between 16 and 156 inclusive. Each ordinal and stride phase can carry any key. A uniform query does not depend on the layout.

The generator can sample a key, answer and revision cell first and then sample the context conditionally. Across equally weighted cells this recovers the same one-episode distribution as selecting the query independently. Training draws those cells independently, and evaluation balances the 64 key × answer × revision cells with 16 draws per cell. All arms for a seed share the same 1,024 full-range evaluation episodes. The four inclusive bands are 16–24, 25–64, 65–104 and 105–156. Pool the latter three by counts for the beyond-window rate. On revised cases, Latest-4 and Stale-4 count four-choice top predictions. Latest-2 compares the latest and stale logits. Ties favor the lower value index.

For curriculum arms, use the same exchangeable layout with lags 16–72 for updates indexed 0–200, then raise the upper lag by the floor of 84 times elapsed ramp steps divided by 500 until the cap reaches 156 at index 700. The final 200 updates use the full distribution. When the cap changes, no site or lag is chosen based on a key, revision, or answer. The 159-token length and query index stay fixed throughout. Changing the layout bound changes the realized training examples even under a matched seed. The held-out evaluation always uses lags 16–156. Wave 54 used 2–156, so comparisons to its results are descriptive.

## Key-blind controls

Fit on 2,048 dev episodes and score on 4,096 disjoint balanced dev episodes. The colon-position-only reader picks a position residue. The position-then-value family picks the nearest colon to a lag or selects one by ordinal. The fitted full-context family also considers counts of current, stale and unbound values. Select the reader by fit-set hits for each scope. Each family must score at most 30% overall and beyond-window. Separately, the cutoff-aware reader takes the modal value among keys whose latest binding is beyond lag 24. It can see the cutoff and context up to the query marker. Require at most 35% on beyond-window episodes.

With the query hidden, each answer has two of the eight latest bindings, giving a 25% unconditional Bayes rate. For a context with K eligible keys, the modal answer has at least ceil(K/4) occurrences and a uniform query is eligible with probability K/8. The exact conditional pigeonhole floor is E[ceil(K/4)] / E[K]. For each count m of early value positions, obtain the number of compatible layouts by subtracting the counts for at least m+1 from those for at least m. The latter are hypergeometric counts on the compressed coordinates with the threshold adjusted for the m-th sorted rank. For each m, enumerate which m of twelve distinguishable key copies come before the cutoff. A key is eligible if all its copies are in that prefix. Weight each subset by its share of the layouts. The resulting floor is **174102267958164/629031730242421 (27.6778%)**. At most three bindings fit in lags 16–24, so K is at least five. The modal eligible class must occur exactly twice because each class occurs twice globally. This makes the floor the exact conditional Bayes rate for this geometry.

| Dev key-blind reader | Overall | Beyond-window |
| --- | ---: | ---: |
| Colon positions alone | 1,021/4,096 (24.93%) | 927/3,709 (24.99%) |
| Position then value | 1,071/4,096 (26.15%) | 992/3,709 (26.75%) |
| Fitted full context | 1,071/4,096 (26.15%) | 992/3,709 (26.75%) |
| Cutoff-aware modal | 1,012/4,096 (24.71%) | 1,012/3,709 (27.28%) |

The empirical context-conditional Bayes average is 27.63%. The maximum untrained dev recall over registered arms, seeds and bands was 29.79%.

## Arms and training

| Arm | KV write/read | Curriculum | Auxiliary supervision | Params | Backbone |
| --- | --- | --- | --- | ---: | ---: |
| `pure_gdn_untied` | None | No | None | 31,087 | 1,334 |
| `reshead_s16_baseline` | Wave 54 Hadamard Soft-KV | No | None | 17,268 | 1,739 |
| `reshead_s16_normkey_ortho` | Normalized Soft-KV with orthogonal initialization | No | None | 17,525 | 1,996 |
| `reshead_s16_lag_curriculum` | Wave 54 Hadamard Soft-KV | Yes | None | 17,268 | 1,739 |
| `reshead_s16_normkey_curriculum` | Normalized Soft-KV with orthogonal initialization | Yes | None | 17,525 | 1,996 |
| `sup_inplace_s16_reshead` | Oracle lexical writes into the same slot on revision | No | Write destination, admission and latest address | 17,268 | 1,739 |

Pure GDN has two blocks and the other arms have one block plus a sixteen-slot bank. The tied head uses the input embedding as the output projection, a rank-four residual adapter, and a vocabulary bias. The untied output weight starts as an embedding copy. The baseline writes into a fixed unit-Hadamard basis with trainable softplus temperature initialized at 4, gate offset −1.2, and a 0.25 current-token key coefficient. The read uses occupancy normalization, log-mass bias and a zero null slot. The read precedes the current offer. The normalized arms L2-normalize projected write keys, queries and mass-normalized slot keys, and use a separate positive learnable inverse read temperature initialized at 4. The 16 × 16 basis is trainable and its rows start orthonormal by seeded Gram–Schmidt. Row normalization is retained during training. This intervention adds 257 parameters and jointly changes normalization, read scale, and the slot basis.

The supervised ceiling uses exact labeled write slots in recall training and the exact causal lexical `K:V` recognizer at inference, including prose. It reserves sixteen destinations (A–P, with A–H used in recall). A same-key write replaces the earlier entry after reading, and the query uses learned content scores with a learned inverse temperature. The oracle has balanced binary write-admission supervision and cross-entropy over the correct latest address, both at unit weight. It measures the ceiling with externally specified write admission and identity, train-time address supervision, and learned readout. The gap to a label-free arm therefore includes differences in both the writer and the training objective. Arms 1–5 train on the four-choice final answer and ordinary next-token prose only.

Fit 768 byte-BPE merges from eight pinned Showcase training documents. Byte IDs are 0–255, the stop/boundary ID is 256 and merge IDs are 257–1024. Recall keys, values and markers are reserved from merges. For prose, reset per normalized paragraph and score every encoded target from the boundary context through the trailing LF. Exclude any paragraph or sentence overlap with train or dev. The dev source is `docs/w38b-i15-d52-kg-2hop-clean.md`. The two held-out scoring sources are `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`. The frozen corpus is 11 scoring paragraphs, one exclusion, 3,374 bytes, 1,463 scored targets and 1,474 total sequence tokens including 11 boundary inputs. Refit BPE and reproduce corpus and baseline manifests when auditing. Compare against training-only add-0.5 byte unigram and boundary-aware contextual bigram references.

Use 900 Adam updates per cell at 0.005, betas 0.9 and 0.999, epsilon 1e-8 and bias correction disabled. Each update draws eight recall episodes and twelve 24-input-token prose windows. The answer cross-entropy has weight 3 and the prose cross-entropy has weight 2.5 with label smoothing 0.1. Recall training, prose training and recall evaluation use separate seed-derived random streams. Development uses only seeds 11, 22, and 33. Record recall and prose descriptively regardless of their levels. Nonfinite losses and a projected run outside the 2,400-second budget block freeze.

## Frozen run and primary decision

Held-out seeds in order are 9994001, 9994012, 9994023, 9994034, 9994045, 9994056, 9994067, and 9994078. Estimate wall time by greedy two-worker scheduling of 48 cells from measured per-arm dev means. The actual wall time and projection must each be positive and at most 2,400 seconds. Run once with `--workers 2` under `nice -n 10` using WSL1 and `/root/tmt-venv-cpu/bin/python`, setting `PYTHONDONTWRITEBYTECODE=1`, the native clone's `src` on `PYTHONPATH`, and single-thread BLAS variables. Under the private `/var/tmp/tmt-w56-d41-i48-d52-bpe-reshead-zero-pos-cue-symmetry` directory, acquire and sync an exclusive 0600 lock before held-out data generation or scoring. Journal each validated cell durably. Publish canonical JSON and independently reproduce all results and Holm p-values. Require exactly zero future-token influence in float32 and float64, exact float64 streaming parity, and float32 streaming drift below 1e-5 at initialization and 1e-4 after Gaussian parameter perturbation (σ = 0.5).

Use paired two-sided Student t tests for nine contrasts. The recall Holm family contains 72 tests (four band rates, pooled beyond-window recall, and three revision rates per contrast). The prose family contains nine tests. Contrasts are baseline minus pure, normalized minus baseline, curriculum minus baseline, combined minus baseline, combined minus pure, combined minus normalized, combined minus curriculum, oracle minus combined, and oracle minus baseline. Report raw and Holm-adjusted p-values and the direction and size of each paired effect.

The primary arm is `reshead_s16_normkey_curriculum`. A pass requires all of: at least 65% mean beyond-window recall, at most two seeds strictly below 40%, strictly positive paired mean recall differences against both the ResHead baseline and pure GDN, and a two-sided paired 90% confidence interval upper endpoint strictly below +0.05 BPB against the ResHead baseline. The positive-effect gates test the direction of the paired means. Report adjusted significance alongside them. Report the oracle minus combined beyond-window gap in percentage points.

## Development evidence

All 18 development cells completed 900 updates with finite final loss in 672.26 s. The projected 48-cell wall time was **1771.75 s** against the 2,400 s cap.

| Arm | Seed 11 beyond | Seed 22 beyond | Seed 33 beyond | Mean beyond | Dev BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 24.68% | 25.27% | 26.15% | 25.37% | 3.7710 |
| `reshead_s16_baseline` | 26.07% | 24.95% | 25.82% | 25.61% | 3.5110 |
| `reshead_s16_normkey_ortho` | 24.68% | 34.73% | 100.00% | 53.14% | 3.5772 |
| `reshead_s16_lag_curriculum` | 22.97% | 25.70% | 24.73% | 24.47% | 3.5270 |
| `reshead_s16_normkey_curriculum` | 24.15% | 25.48% | 24.95% | 24.86% | 3.4658 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 3.6229 |

### Pre-freeze verification

- Targeted pytest, root under umask `0077` · 238 passed in 107.40s (0:01:47)
- Unprivileged permission regressions under umask `0077` · 10 passed, 222 deselected in 16.97s
- Unprivileged permission regressions under umask `0022` · 10 passed, 222 deselected in 21.14s
- Across all six arms, maximum float32 logit drift was 9.872019e-07 at initialization and 1.430511e-05 under perturbation. All float64 drift and future-token influence were exactly 0.0.

- Controls LF SHA-256 `8c04a68b143a1270a2be22a3a225a3c3a3f7f00fdf552e723d37337dfeaf770b`
- Dev LF SHA-256 `d0aee3da04fd5f2bba70979e31c26d74ad421a30e5d3f44749840705069a02d4`
- Key-blind LF SHA-256 `84737e6942ed8ba6a3e0c9ecd44f776ff8112c3463edcf8e2d466cef806d6a3c`

### Verbatim development output

```text
Published /var/tmp/tmt-w56-dev/controls.json with maximum untrained recall 29.79%
dev 11/pure_gdn_untied 52.76s
dev 11/reshead_s16_baseline 82.06s
dev 11/reshead_s16_normkey_ortho 99.89s
dev 11/reshead_s16_lag_curriculum 82.53s
dev 11/sup_inplace_s16_reshead 61.66s
dev 11/reshead_s16_normkey_curriculum 92.24s
dev 22/pure_gdn_untied 53.56s
dev 22/reshead_s16_baseline 84.39s
dev 22/reshead_s16_normkey_ortho 83.69s
dev 22/reshead_s16_lag_curriculum 74.53s
dev 22/reshead_s16_normkey_curriculum 83.67s
dev 22/sup_inplace_s16_reshead 55.05s
dev 33/pure_gdn_untied 47.62s
dev 33/reshead_s16_baseline 68.53s
dev 33/reshead_s16_normkey_ortho 76.88s
dev 33/reshead_s16_lag_curriculum 87.29s
dev 33/reshead_s16_normkey_curriculum 85.39s
dev 33/sup_inplace_s16_reshead 57.08s
Published /var/tmp/tmt-w56-dev/dev.json after 672.26s
```
