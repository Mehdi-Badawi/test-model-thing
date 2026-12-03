# Wave 49 preregistration · D#41 × I#48 × D#52

Wave 49 starts at Showcase commit `5b68ae13602e2ac337f71461ed7f3b8e40486727` and adds exactly six files: five at freeze and the report afterward. Wave 47B (`V = 1025` real BPE, label-free orthogonal Hadamard soft KV) found that untied soft KV reaches 85.94% beyond-window recall at 31,072 parameters. Full tying (15,697 parameters) won prose (3.4431 BPB) but fell to 72.98% recall with a 12.8 pp seed SD, and the W39 decoupled head (16,834 parameters) kept 80.86% recall at +0.170 BPB against full tying. The reinvested arm collapsed on four of eight seeds (53.68%, 3.6502 BPB). Wave 49 asks whether a zero-initialised residual adapter on a fully tied head, and a stabilised reinvestment, remove those costs. No arm receives an auxiliary teacher label.

## Questions

**Q1. Residual-adapter tied head.** `gdn_soft_kv_tied_reshead` ties the input and output embedding fully, with no gradient scaling, and adds a rank-4 residual adapter whose second factor starts at zero. At step 0 its head equals the plain tied head, so it should keep full tying's prose geometry. Does the adapter give soft-KV readout the orthogonal subspace that the decoupled head provided, without the decoupled head's prose cost? The comparisons are arm 5 against arms 2, 3 and 4.

**Q2. Stabilised reinvestment.** Tying with the adapter saves 14,224 head parameters. Arm 6 spends them on a three-block, wider stack that is built to train stably: RMSNorm, zero-initialised branch outputs and 1/√depth residual scaling. Its total matches arm 2 within 2.00%. Does it beat `gdn_soft_kv_untied` on held-out prose BPB or recall, and does it avoid the chance-level collapse seen in Wave 47B?

## Arms

All arms read BPE tokens through a 1,025-entry embedding of width 14. Soft-KV arms share one eight-slot bank of ten-dimensional keys and values with fixed Sylvester H8 anchors padded to ten dimensions, a learned softplus temperature initialised to 4 and a fixed gate offset of −1.2. This is the Wave 46 and 47B bank, unchanged. The first GDN block reads the encoder. Later blocks read the residual stream.

| # | Arm | GDN stack | Output head | KV bank |
| --- | --- | --- | --- | --- |
| 1 | `pure_gdn_untied` | 2 blocks, rank 7 | untied 1,025 × 14 plus bias | none |
| 2 | `gdn_soft_kv_untied` | 1 block, rank 5 | untied | soft |
| 3 | `gdn_soft_kv_tied_full` | 1 block, rank 5 | plain tied, no bias | soft |
| 4 | `gdn_soft_kv_tied_decoupled` | 1 block, rank 5 | W39 decoupled low-rank tied (α = 0.25) | soft |
| 5 | `gdn_soft_kv_tied_reshead` | 1 block, rank 5 | tied plus zero-initialised residual adapter | soft |
| 6 | `gdn_soft_kv_tied_reinvested_stab` | 3 stabilised blocks, rank 7, feed-forward width 154 | same head as arm 5 | soft |

**Reshead.** With `h` the trunk's final LayerNorm output, `h_out = rms_norm(h) · g + (h @ U) @ V`, and the logits are `h_out @ E.T + b` for the shared embedding `E`. `g` (14 values) starts at 1, `V` (4 × 14) at 0, `b` (1,025 values) at 0, and `U` (14 × 4) is Gaussian with scale 1/√14. The embedding receives the full head gradient. Because `h` already has unit RMS, the RMS rescaling is an identity at step 0, and with `V = 0` the head equals the tied head. Only `V` receives gradient at step 0. `U` starts to learn once `V` leaves zero. The test suite pins both properties.

**Stabilised blocks.** Each of the three blocks uses RMSNorm in place of LayerNorm, zero-initialised delta-memory and feed-forward output projections, and scales both residual branches by 1/√3. A freshly built stack passes the embedding unchanged to the bank and head. The output projections receive gradient first, then the rest of the block. All other arms keep the original LayerNorm GDN block.

**Untied head initialisation.** The untied head of arms 1 and 2 starts as a copy of the embedding and then trains separately. This is a calibration choice, explained below, and it gives untied heads the copy-aligned readout that tied heads have by construction.

| # | Total parameters | Backbone parameters | Embedding, norm and head |
| --- | --- | --- | --- |
| 1 | 31,087 | 1,334 | 29,753 |
| 2 | 31,072 | 1,319 | 29,753 |
| 3 | 15,697 | 1,319 | 14,378 |
| 4 | 16,834 | 1,319 | 15,515 |
| 5 | 16,848 | 1,319 | 15,529 |
| 6 | 30,992 | 15,463 | 15,529 |

Backbones of arms 1–5 differ by 1.1372%. Arms 2 and 6 differ by 0.2581% in total, arms 2 and 1 by 0.0483%, and arms 4 and 5 by 0.0832%. Arms 3 and 5 share a backbone and differ by 1,151 total parameters, the adapter's bias, gain and low-rank factors. Tying saves 14,224 head parameters with the adapter, 14,238 with the decoupled head and 15,375 when full. Every registered pairing must stay at or below 2.00%, computed as (maximum − minimum) / minimum.

Persistent soft-KV state is 728 B (14 carried floats plus 8 × 21 bank floats). Recurrent state is 448 B (arm 1), 156 B (arms 2–5) and 644 B (arm 6).

## Tokenizer and prose

Token IDs 0–255 are raw bytes, ID 256 is the stop and boundary token, and IDs 257–1,024 are 768 BPE merges. The merge list is fit deterministically on the training prose only: the eight Wave 46 train documents after the paragraph filter. The pretokenizer splits optional-space letter runs, digit runs, other-symbol runs and whitespace. Ties go to the lower pair. No merge may contain a reserved byte, so every key A–P, value W–Z and marker `:`, `;` and `?` stays one token in any context. The fit never reads the dev or held-out text. The merge list has SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`, identical to Wave 47B's because the training documents and algorithm are unchanged. The audit refits it and compares.

Each prose record is its normalised paragraph plus one LF, prefixed with the stop token. The model scores every token, so every raw UTF-8 byte is scored once. Bits per byte is total token NLL in bits divided by raw UTF-8 bytes. The byte-unigram and byte-bigram references use training prose only with add-0.5 smoothing over 256 symbols and score the same bytes. Training excerpts are 24-token windows, 12 per update, and the prose loss uses label smoothing 0.1. Evaluation uses plain cross entropy.

Train on the eight Wave 46 train documents and calibrate on `docs/w38b-i15-d52-kg-2hop-clean.md`. The held-out documents are `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`. These are the same two documents Wave 47B scored, so the held-out text is reused while every seed is new. Overlapping normalised paragraphs and sentences are filtered against train and dev, and zero overlap must remain. The held-out text is not read before the lock, so its byte count and references are not pinned here. The report states them from the run.

## Recall and the delimiter role cue

Each seeded 177-token episode samples a uniform permutation of A–P. The first four letters are targets and the other twelve are decoys, so every letter is a target with probability 0.25. A target binding is `K:V` and a decoy binding is `K;V`. All values are W, X, Y or Z. The query is `?K`, and the scored token is one of the four value tokens. Two genuine revisions with differing stale values precede all current writes. Eighteen bound and twelve unbound value tokens compete for eight slots. Half the probes query a revised key. Every arm sees the identical token episodes. Score 128 balanced probes per seed and lag (16, 48, 80, 128). Beyond-window recall averages @48, @80 and @128. Latest-of-4, stale-of-4 and latest-of-2 pool the revised-key probes over lags. Ties favour the lower value index. Chance is 25% for four choices and 50% for two. Training uses an independent stream with lag jitter of ±4, ±8, ±8 and ±8.

**Disclosed role cue.** The target delimiter `:` and the decoy delimiter `;` are different tokens, so a model can in principle learn that `;` bindings never matter. This is an input cue that every arm sees identically, and it is not an auxiliary label: no loss term, argument or tensor carries the role. The cue narrows the competition for the eight slots, so absolute recall here is not a clean estimate of recall under indistinguishable distractors. Wave 48 is cited as the matched-delimiter control for this cue. Its artifacts are not part of base `5b68ae1`, and Wave 49 neither reads nor depends on them. The arm contrasts below are paired on the same cue, so they remain interpretable.

## Training and calibration

All arms optimise recall cross entropy (weight 3) and label-smoothed prose next-token cross entropy (weight 2.5). Use Adam at 0.003, betas 0.9 and 0.999, epsilon 1e-8, bias correction disabled, 900 updates of eight recall episodes and twelve prose windows. The loss function takes no teacher argument. The soft bank must backpropagate to its write projections from these two terms alone.

Wave 47B used recall weight 1. The first Wave 49 calibration with that weight and a randomly initialised untied head failed the zero-collapse gate for all three gated arms, and every later attempt is recorded here. Beyond-window recall on dev seeds 11, 22 and 33:

| Attempt | `gdn_soft_kv_untied` | `gdn_soft_kv_tied_reshead` | `gdn_soft_kv_tied_reinvested_stab` |
| --- | --- | --- | --- |
| recall weight 1, 900 updates | 74.2 / 43.2 / 22.7 | 57.6 / 87.5 / 77.6 | 82.3 / 41.1 / 76.8 |
| recall weight 3, 900 updates | 77.9 / 89.8 / 29.7 | 91.7 / 87.0 / 91.4 | not run |
| recall weight 1, 1,500 updates | 79.4 / 72.4 / 28.9 | 77.3 / 91.9 / 81.0 | not run |
| recall weight 3, 1,200 updates | 83.9 / 87.5 / 25.5 | 92.4 / 89.3 / 88.3 | not run |
| **frozen: weight 3 plus embedding-copy untied head, 900 updates** | **90.4 / 90.1 / 90.6** | **91.7 / 87.0 / 91.4** | **81.0 / 81.5 / 89.8** |

Seed 33 left the untied arm at chance in every variant, including a doubled learning rate (24.2%), sixteen recall episodes per update (46.4%) and recall weight 6 (22.9%). A step-by-step trace showed its recall loss pinned at ln 4 for all 900 updates, while the reshead arm left the plateau by update 250. The untied head's value rows start unrelated to the embedding rows that the bank carries, and that arm sometimes never finds the alignment. Initialising the untied head from the embedding removed the plateau for both untied arms. Calibration used dev seeds only, and none of the held-out seeds or text was read. The decoupled arm (arm 4) is not a gated arm and collapsed on dev seed 33 (23.70%), which matches the seed instability Wave 47B reported for tied heads.

## Freeze gates and lock

Dev seeds are 11, 22 and 33. Check all 78 untrained cells (13 seeds by six arms) and require all 312 four-choice lag counts to have accuracy strictly below 45%. The dev-seed untrained maximum must also stay at or below 37.5%. Train all 18 dev cells (three seeds by six arms) and require:

1. `gdn_soft_kv_untied`, `gdn_soft_kv_tied_reshead` and `gdn_soft_kv_tied_reinvested_stab` each reach at least 70% beyond-window recall on every dev seed, with no collapse.
2. Every arm is at least 0.50 BPB below the dev unigram and strictly below the dev bigram in every dev cell.
3. The 60-cell, three-worker schedule projection at nice 10, from mean dev wall seconds per arm, is at most 1,800 s.
4. Future-token influence is exactly 0.0 and streaming logits match the sequence logits for every arm at default initialisation and after additive Gaussian noise with σ = 0.5. Float64 gates at 1e-5. Float32 is reported beside it and bounded at 1e-3, because 0.995-retention recurrences amplify one-ulp differences across 177 steps.
5. At least 110 targeted tests pass under both `umask 0077` and `umask 0022`, including journal validation of overflow integers (10³⁰⁸ and 10⁴⁰⁰), deeply nested JSON, count bounds, registered parameter counts, and lock, root and umask hygiene.

The fresh held-out seeds are `9921001, 9921012, 9921023, 9921034, 9921045, 9921056, 9921067, 9921078, 9921089, 9921100`. A pickaxe scan of every git ref in the working repository, and of the local operations memory clone at `1f92d19`, found none of these literals. No experiment has used them. Freeze the code and evidence before acquiring `/var/tmp/tmt-w49-d41-i48-d52-bpe-tying-reshead-reinvest/held_out_w49.lock`. Create it exclusively with `O_EXCL|O_NOFOLLOW`, mode 0600 pinned on the descriptor, under a 0700 directory that this run creates, fsync the file and directory, and read the held-out prose only in the process that owns the lock. There is one execution with three workers at nice 10 and no restart after lock acquisition. Journal one row per seed and arm and a terminal run metadata record.

## Paired contrasts and decisions

Use paired, two-sided Student t with n = 10, df = 9 and α = 0.05. One Holm family covers 80 recall tests (ten contrasts across eight outcomes). A second family covers ten prose BPB tests. Each difference is first arm minus second.

| First arm | Second arm | Purpose |
| --- | --- | --- |
| `gdn_soft_kv_tied_full` | `gdn_soft_kv_untied` | W47B replication: full tying at matched backbone |
| `gdn_soft_kv_tied_decoupled` | `gdn_soft_kv_untied` | W47B replication: decoupled tying |
| `gdn_soft_kv_tied_decoupled` | `gdn_soft_kv_tied_full` | W47B replication: decoupled versus full |
| `gdn_soft_kv_tied_reshead` | `gdn_soft_kv_untied` | Q1: interference against untied |
| `gdn_soft_kv_tied_reshead` | `gdn_soft_kv_tied_full` | Q1: value of the adapter over plain tying |
| `gdn_soft_kv_tied_reshead` | `gdn_soft_kv_tied_decoupled` | Q1: Pareto comparison at matched size |
| `gdn_soft_kv_tied_reinvested_stab` | `gdn_soft_kv_untied` | Q2: reinvestment at matched total |
| `gdn_soft_kv_tied_reinvested_stab` | `gdn_soft_kv_tied_reshead` | Q2: value of the reinvested backbone |
| `gdn_soft_kv_untied` | `pure_gdn_untied` | soft-KV benefit |
| `gdn_soft_kv_tied_reinvested_stab` | `pure_gdn_untied` | full system versus plain baseline |

**Q1 rules.** Against arm 2, interference means a negative beyond-window difference with Holm p < 0.05. The adapter preserves recall only when the whole 95% interval of that difference lies within ±10 pp, because non-significance at n = 10 is not equivalence. Otherwise Q1's recall verdict is inconclusive. The adapter preserves full tying's prose when the upper 95% bound of its BPB difference against arm 3 is at most +0.05. It beats arm 4 on a metric only with Holm p < 0.05 in its favour. Arm 5 is called **Pareto-better than arm 4** only if both point estimates favour arm 5 (beyond-window recall higher, BPB lower), at least one of the two is Holm-significant, and neither is Holm-significantly worse.

**Q2 rules.** Arm 6 wins a metric only with Holm p < 0.05 against arm 2 in its favour: BPB lower, or beyond-window recall higher. Prose and recall are decided separately. A seed collapses when its beyond-window recall is below 40%. The report counts collapsed seeds for arms 2, 4, 5 and 6, descriptively. Report every registered contrast regardless of outcome, and a held-out joint pass for each arm: at least 55% beyond-window recall, at least 0.50 BPB gain over the unigram and a strict bigram gain.

## Frozen evidence

All 78 untrained cells passed before freeze with a maximum of **34.38%**. The dev-seed maximum was 32.81% and the held-out-seed maximum 34.38%. Dev unigram and bigram scored 4.825210 and 4.048595 BPB over 3,455 bytes in 1,460 tokens across 11 paragraphs. The 18 dev cells took 436.3 s with three workers at nice 10. Mean wall seconds per arm were 46.2, 47.2, 47.1, 47.9, 47.8 and 125.4, and the 60-cell projection is **1,274.86 s**. Every gate passed. Dev means over seeds 11, 22 and 33:

| Arm | @16 | @48 | @80 | @128 | Beyond mean | Beyond by seed 11 / 22 / 33 | BPB | Unigram gain | Bigram gain | Untrained dev max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 25.78% | 24.22% | 26.04% | 25.78% | 25.35% | 25.26% / 26.04% / 24.74% | 3.801084 | +1.024126 | +0.247511 | 30.47% |
| `gdn_soft_kv_untied` | 96.88% | 92.19% | 89.32% | 89.58% | 90.36% | 90.36% / 90.10% / 90.62% | 3.701006 | +1.124204 | +0.347589 | 32.81% |
| `gdn_soft_kv_tied_full` | 95.83% | 91.15% | 88.28% | 86.72% | 88.72% | 85.16% / 92.45% / 88.54% | 3.580547 | +1.244663 | +0.468048 | 31.25% |
| `gdn_soft_kv_tied_decoupled` | 72.66% | 71.88% | 65.89% | 64.58% | 67.45% | 86.46% / 92.19% / 23.70% | 3.781418 | +1.043792 | +0.267178 | 32.03% |
| `gdn_soft_kv_tied_reshead` | 96.35% | 91.93% | 90.89% | 87.24% | 90.02% | 91.67% / 86.98% / 91.41% | 3.601419 | +1.223790 | +0.447176 | 31.25% |
| `gdn_soft_kv_tied_reinvested_stab` | 94.53% | 90.89% | 83.59% | 77.86% | 84.11% | 80.99% / 81.51% / 89.84% | 3.571557 | +1.253653 | +0.477038 | 32.03% |

Parity uses seed 11 and the registered 177-token probe, with merged tokens mixed in after position 120. The gate is the float64 column.

| Arm | Float32 init | Float32 σ = 0.5 | Float64 init | Float64 σ = 0.5 | Future influence |
| --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 6.56e-07 | 1.03e-05 | 0 | 0 | 0.0 |
| `gdn_soft_kv_untied` | 3.73e-07 | 3.81e-06 | 0 | 0 | 0.0 |
| `gdn_soft_kv_tied_full` | 3.73e-07 | 3.10e-06 | 0 | 0 | 0.0 |
| `gdn_soft_kv_tied_decoupled` | 4.02e-07 | 9.54e-06 | 0 | 0 | 0.0 |
| `gdn_soft_kv_tied_reshead` | 3.58e-07 | 9.54e-06 | 0 | 0 | 0.0 |
| `gdn_soft_kv_tied_reinvested_stab` | 2.68e-07 | 1.81e-05 | 0 | 0 | 0.0 |

Targeted tests: 269 passed under `umask 0077` and 269 passed under `umask 0022`.

Controls LF SHA-256 `bae4b07aeabb3ba273e497c64ba73b2fdc0efc952fa1619a39d0f0ecb0a72811`

Dev LF SHA-256 `cd86ce001b02fb1ba2467d514fb1dda51f84b95ebcaed7137a017ba79ab27dc5`
