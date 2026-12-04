# Wave 57 preregistration · D#41 × I#48 × D#52

Test whether self-surprisal write admission, content-addressed soft overwriting, or their combination reliably improves recall under the Wave 56 exchangeable all-colon conditions. Wave 56's supervised writer reached 100% beyond-window recall while the label-free combined arm collapsed on seven of eight seeds. The pinned Showcase base is `a727d0f7bd3fee62075cf13c8da885d647fe8e66`.

## Exchangeable recall

Each 159-byte episode has eight keys A–H, two latest values per class W–Z, and four uniformly chosen keys with one stale write each. Each stale value is drawn uniformly from the three alternatives to the associated latest value. All twelve writes use the same `K:V` delimiter. Choose twelve compressed coordinates uniformly without replacement and add twice the sorted rank to obtain a uniform set of nonoverlapping triples. Assign the eight singleton key labels and four extra labels to positions by uniform shuffle, with the later write for a duplicated key defining its current value. Place twelve unbound W–Z noise bytes uniformly outside the writes and final `?K` query. The value-to-query lag is between 16 and 156 inclusive. Each ordinal and stride phase can carry any key. A uniform query does not depend on the layout.

The generator can sample a key, answer and revision cell first and then sample the context conditionally. Across equally weighted cells this recovers the same one-episode distribution as selecting the query independently. Training draws those cells independently, and evaluation balances the 64 key × answer × revision cells with 16 draws per cell. All arms for a seed share the same 1,024 full-range evaluation episodes. The four inclusive bands are 16–24, 25–64, 65–104 and 105–156. Pool the latter three by counts for the beyond-window rate. On revised cases, Latest-4 and Stale-4 count four-choice top predictions. Latest-2 compares the latest and stale logits. Ties favor the lower value index.

## Key-blind controls

Fit on 2,048 dev episodes and score on 4,096 disjoint balanced dev episodes. The colon-position-only reader picks a position residue. The position-then-value family picks the nearest colon to a lag or selects one by ordinal. The fitted full-context family also considers counts of current, stale and unbound values. Select the reader by fit-set hits for each scope. Each family must score at most 30% overall and beyond-window. Separately, the cutoff-aware reader takes the modal value among keys whose latest binding is beyond lag 24. It can see the cutoff and context up to the query marker. Require at most 35% on beyond-window episodes.

With the query hidden, each answer has two of the eight latest bindings, giving a 25% unconditional Bayes rate. For a context with K eligible keys, the modal answer has at least ceil(K/4) occurrences and a uniform query is eligible with probability K/8. The exact conditional pigeonhole floor is E[ceil(K/4)] / E[K]. For each count m of early value positions, obtain the number of compatible layouts by subtracting the counts for at least m+1 from those for at least m. The latter are hypergeometric counts on the compressed coordinates with the threshold adjusted for the m-th sorted rank. For each m, enumerate which m of twelve distinguishable key copies come before the cutoff. A key is eligible if all its copies are in that prefix. Weight each subset by its share of the layouts. The resulting floor is **174102267958164/629031730242421 (27.6778%)**. At most three bindings fit in lags 16–24, so K is at least five. The modal eligible class must occur exactly twice because each class occurs twice globally. This makes the floor the exact conditional Bayes rate for this geometry.

Require every untrained seed/arm, across all four bands and pooled beyond-window recall, to score strictly below 45%. The fitted full-context and cutoff-aware controls use the same 4,096 disjoint evaluation episodes.

| Development control | Overall | Beyond-window |
| --- | ---: | ---: |
| Colon positions alone | 1,021/4,096 (24.93%) | 927/3,709 (24.99%) |
| Position then value | 1,071/4,096 (26.15%) | 992/3,709 (26.75%) |
| Fitted full context | 1,071/4,096 (26.15%) | 992/3,709 (26.75%) |
| Cutoff-aware modal | 1,012/4,096 (24.71%) | 1,012/3,709 (27.28%) |

The maximum untrained dev recall was 29.79%. The empirical conditional Bayes rate was 27.63%.

## Arms

| Arm | Write rule | Trainable parameters | Backbone parameters |
| --- | --- | ---: | ---: |
| `pure_gdn_untied` | No bank | 31,087 | 1,334 |
| `reshead_s16_baseline` | Wave 56 soft Hadamard | 17,268 | 1,739 |
| `reshead_s16_surprisal_write` | Hadamard and surprisal gate | 17,268 | 1,739 |
| `reshead_s16_content_overwrite` | Content match and soft allocation | 17,268 | 1,739 |
| `reshead_s16_surprisal_content` | Both treatments | 17,268 | 1,739 |
| `sup_inplace_s16_reshead` | Supervised lexical overwrite | 17,268 | 1,739 |

All arms use dimension 14 and feed-forward spread 128. Pure GDN has two rank-seven recurrent blocks and an untied head initialized from a copy of the embedding. All other arms use one rank-five block with 16 slots, 16-dimensional keys and values, and an embedding-tied head with a rank-four residual adapter, gain, and vocabulary bias. They share paired initialization and Wave 56 lexical projections, including the 0.25 current-token contribution to the offer key. Label-free reads precede the current write and preserve the Wave 56 mass-normalized values and keys, log-mass bias, null slot, and scaled dot-product read.

Surprisal uses the detached full ResHead logits from the previous step, including its KV read. At token t, compute NLL against the observed x_t and subtract the EMA through t−1. The EMA starts at log(1025), updates at 0.05, and the centered NLL enters the write-gate logit with gain 1. The first token uses zero bias. The intervention adds a persistent prior-logit vector, EMA scalar and one Boolean (4,105 bytes in float32), with unchanged parameter count. Because the previous prediction includes the evolving bank, sequence execution follows write order.

Content routing uses cosine similarity between the projected offer and stored key, weighted by the slot's occupancy. A sigmoid on the maximum weighted similarity (threshold 0.60, slope 12) mixes two routes. For matching, softmax weights existing slots by weighted cosine. For allocation, softmax considers fixed Hadamard affinity and subtracts three times occupancy. Both use the existing trainable positive inverse temperature (initialized at 4). The sigmoid write gate starts with the baseline offset −1.2. Each key, value and mass slot interpolates toward the current offer at gate times route. A diversity penalty (0.02 times 16 times the summed squared deviation of normalized accepted mass from uniform) and routing impurity penalty (0.01 times mean 1 minus squared route norm) are averaged across recall and prose batches. Admission is detached in the diversity weighting. This treatment couples content similarity, occupancy-biased allocation and the two penalties. The combined arm adds the surprisal bias to those changes. Content routing adds zero trainable parameters and zero persistent bytes.

The supervised reference uses exact lexical write slots at inference and in-place assignment on revision. It adds unit-weight admission and latest-address losses in recall training and uses a learnable inverse read temperature in place of the baseline's inverse write temperature. That comparison bundles admission, address supervision and write/read differences.

Fit 768 byte-BPE merges from eight pinned Showcase training documents. Byte IDs are 0–255, the stop/boundary ID is 256 and merge IDs are 257–1024. Recall keys, values and markers are reserved from merges. For prose, reset per normalized paragraph and score every encoded target from the boundary context through the trailing LF. Exclude any paragraph or sentence overlap with train or dev. The dev source is `docs/w38b-i15-d52-kg-2hop-clean.md`. The two held-out scoring sources are `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`. The frozen corpus is 11 scoring paragraphs, one exclusion, 3,374 bytes, 1,463 scored targets and 1,474 total sequence tokens including 11 boundary inputs. Refit BPE and reproduce corpus and baseline manifests when auditing. Compare against training-only add-0.5 byte unigram and boundary-aware contextual bigram references.

## Training and decision

Both training streams use dev seeds 11, 22 and 33 only before freeze. Wave 56's namespace and deterministic episode geometry are preserved to reproduce its dev inputs. Each arm uses 325 shared-budget updates. Each update draws eight recall episodes and twelve 24-input-token prose windows. Adam uses learning rate 0.005, betas 0.9 and 0.999, epsilon 1e-8 and bias correction disabled. The four-choice final-answer cross-entropy has weight 3 and next-token prose cross-entropy has weight 2.5 with smoothing 0.1. Only the oracle consumes admission or address labels.

The recall scorer batches 64 episodes. The label-free sequential writers batch bank-independent offer projections. The content-only scorer skips intermediate bank reads when only the final query is scored. Both surprisal arms compute every prior prediction. Two 30-update pilots on the dev cohort measured 256.69 s with the original evaluation path and 142.58 s with the batched path. Fitting per-arm fixed cost and per-update cost from the second pilot selected 325 updates, the largest multiple of 25 with a modeled wall time at or below 1,900 s. Its modeled time was 1,894.57 s. The 900-update Wave 56 schedule projected to 4,898.68 s with Wave 57's writers. The final projection uses the measured full development run with the selected budget.

Held-out seeds in order are 9995001, 9995012, 9995023, 9995034, 9995045, 9995056, 9995067 and 9995078. Each seed is the unit of inference (n = 8, df = 7). Run once from the five-file direct-child freeze. Use two WSL CPU workers, `nice -n 10`, `PYTHONDONTWRITEBYTECODE=1`, the native clone's `src` on `PYTHONPATH`, and single-thread BLAS variables. Wait for a quiet Host R before each timed mode. Require projected runtime under 2,150 s from greedy two-worker scheduling of dev per-arm mean cell times. Cap wall time at 2,400 s. The execution lock precedes held-out data generation. Journal each validated cell and publish canonical JSON. Use `--mode audit --before-report` before the report commit and the default `--mode audit` against the committed digest pins. Verify exact zero future-token influence on both logits and the centered surprisal traces in float32 and float64.

Audit the clean freeze checkout or its direct report-only child. The audit resolves the checkout commit once, reads each artifact once, reconstructs the canonical payload and decision flags, and checks Student-t and Holm probabilities and intervals independently to within 1e-12.

Use paired two-sided Student t tests. The nine contrast pairs are each of the three treatments minus each of the two baselines, ResHead baseline minus pure GDN, and oracle minus combined and ResHead baseline. Holm-adjust over 72 recall tests (four lag bands, pooled beyond-window, Latest-4, Stale-4 and Latest-2 for each contrast) and over the separate nine prose tests. The combined treatment is primary. Apply the same joint criterion to each single treatment. Each requires mean beyond-window recall at least 65%, at most two seeds below 40%, strictly positive beyond-window paired mean differences and Holm p strictly below 0.05 against both baselines, and a paired two-sided 90% prose interval upper endpoint at most +0.05 BPB against ResHead baseline. The noninferiority decision uses that interval. Report the adjusted prose tests separately.

## Pre-freeze verification

The length-159 probes measured future-token influence of exactly 0.0 on all six arms' logits and on both surprisal traces in float32 and float64. They perturbed suffixes of a mixed raw-byte and BPE episode at initialization and after adding Gaussian parameter noise with σ = 0.5. The short-sequence regressions also perturb each future position individually. Streaming logit drift was 0.0 in float64. In float32, the maxima were 9.872019e-07 at initialization and 2.133846e-05 after perturbation.

- Controls LF SHA-256 `1a5e1d0b43097454cfbec65bef5c32778321eb81302948620412d975cb8d2e4b`
- Key-blind LF SHA-256 `84737e6942ed8ba6a3e0c9ecd44f776ff8112c3463edcf8e2d466cef806d6a3c`
- Dev LF SHA-256 `8039ce500fbbbc6d593219629710b923a5824c67229460730a5a56c989f7ff30`

## Full development evidence

All 18 dev cells completed 325 updates with finite final loss in 769.91 s. The measured projection for 48 cells was **1908.94 s** against the 2,150 s projection limit.

| Arm | Seed 11 beyond | Seed 22 beyond | Seed 33 beyond | Mean beyond | Dev BPB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 24.57% | 25.16% | 25.60% | 25.11% | 3.57951 |
| `reshead_s16_baseline` | 24.57% | 24.95% | 25.60% | 25.04% | 3.51601 |
| `reshead_s16_surprisal_write` | 24.57% | 24.95% | 25.60% | 25.04% | 3.53645 |
| `reshead_s16_content_overwrite` | 24.36% | 24.62% | 25.38% | 24.79% | 3.54279 |
| `reshead_s16_surprisal_content` | 25.11% | 24.95% | 24.84% | 24.96% | 3.52085 |
| `sup_inplace_s16_reshead` | 100.00% | 100.00% | 100.00% | 100.00% | 3.54570 |

Targeted root pytest under umask 0077 · 270 passed in 168.45s (0:02:48)
