# Wave 47B preregistration · D#41 × I#48 × D#52

Wave 47B starts at Showcase commit `431ee975883915220a5d00706916644236229444` and adds exactly six files: five at freeze and the report afterward. Wave 39 showed that the `tied_decoupled_lowrank_scale` head removes early BPE tying drag and removes most output-head parameters. Wave 46 showed that a label-free orthogonal soft-KV bank reaches 68.44% beyond-window recall with zero lexical key shortcuts. Wave 47B crosses the two on a BPE vocabulary of 1,025 tokens. No arm receives an auxiliary teacher label.

## Questions

**A. Backbone-matched interference.** With matched GDN backbones, does full tying or the W39 decoupled low-rank tying degrade or preserve label-free soft-KV recall? The matched comparisons are arms 3, 4 and 5.

**B. Total-parameter reinvestment.** Tying removes about 14.2k–15.4k head parameters. Arm 6 spends them on a deeper GDN stack with wider feed-forwards so that its total parameters match arm 3 within 2.00%. Does it beat `gdn_soft_kv_untied` on held-out prose BPB or recall?

## Arms

All arms read BPE tokens with a 1,025-entry embedding of width 14. Soft-KV arms share one eight-slot bank of ten-dimensional keys and values with fixed Sylvester H8 anchors padded to ten dimensions, a learned softplus temperature initialised to 4 and a fixed gate offset of −1.2. The bank, its read and the write projections are the Wave 46 stabilised design, rebuilt at token level. The first GDN block reads the encoder. Later blocks read the residual stream.

| # | Arm | GDN stack | Output head | KV bank |
| --- | --- | --- | --- | --- |
| 1 | `pure_gdn_untied` | 2 blocks, rank 7 | untied 1,025 × 14 plus bias | none |
| 2 | `pure_gdn_tied_decoupled` | 2 blocks, rank 7 | W39 decoupled low-rank tied | none |
| 3 | `gdn_soft_kv_untied` | 1 block, rank 5 | untied | soft |
| 4 | `gdn_soft_kv_tied_full` | 1 block, rank 5 | plain tied, no bias | soft |
| 5 | `gdn_soft_kv_tied_decoupled` | 1 block, rank 5 | W39 decoupled low-rank tied | soft |
| 6 | `gdn_soft_kv_tied_decoupled_reinvested` | 3 blocks, rank 7, feed-forward width 154 | W39 decoupled low-rank tied | soft |

The decoupled head scales the head's backward gradient into the shared embedding by α = 0.25, adds a rank-4 residual with initial scale 0.05 and a vocabulary bias, exactly as in W39. Backbone parameters are the GDN blocks and the soft bank. Embedding, final norm and head are outside the backbone.

| # | Total parameters | Backbone parameters | Embedding, norm and head |
| --- | --- | --- | --- |
| 1 | 31,087 | 1,334 | 29,753 |
| 2 | 16,849 | 1,334 | 15,515 |
| 3 | 31,072 | 1,319 | 29,753 |
| 4 | 15,697 | 1,319 | 14,378 |
| 5 | 16,834 | 1,319 | 15,515 |
| 6 | 31,062 | 15,547 | 15,515 |

Arms 1–5 have a backbone spread of 1.1372%. Arms 3 and 6 differ by 0.0322% in total. Arms 4 and 5 have identical backbones and differ by 1,137 total parameters (7.2434%), the cost of the decoupled head's bias and residual. Tying saves 15,375 head parameters when full and 14,238 when decoupled. Both spreads must stay at or below 2.00%, calculated as (maximum − minimum) / minimum.

Persistent soft-KV state is 728 B (14 carried floats plus 8 × 21 bank floats). The brief's 768 B figure belongs to Wave 46's width of 24. Width 14 is the width at which tying saves the stated 13k–15k head parameters at V = 1,025, so the registered state is 728 B. Recurrent state is 448 B (arms 1, 2), 156 B (arms 3–5) and 644 B (arm 6).

## Tokenizer and prose

Token IDs 0–255 are raw bytes, ID 256 is the stop and boundary token, and IDs 257–1,024 are 768 BPE merges. The merge list is fit deterministically on the training prose only: the eight train documents of Wave 46 after its paragraph filter. The pretokenizer splits optional-space letter runs, digit runs, other-symbol runs and whitespace. Ties go to the lower pair. No merge may contain a reserved byte, so every key A–P, value W–Z and marker `:`, `;` and `?` stays one token in any context. The fit never reads the dev or held-out text. The merge list has SHA-256 `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`. The audit refits it from the training prose and compares.

Each prose record is its normalized paragraph plus one LF, prefixed with the stop token as the first context. The model scores every token, so every raw UTF-8 byte is scored exactly once. Bits per byte is total token NLL in bits divided by raw UTF-8 bytes. The byte-unigram and byte-bigram references use training prose only with add-0.5 smoothing over 256 symbols. They score the same bytes. The first byte of a record conditions on the same boundary context, and every other byte on the preceding byte, even when that byte lies in an earlier token. Token boundaries never change the scored bytes. Training excerpts are 24-token windows (25 tokens with the target), 12 per update, and the prose loss uses label smoothing 0.1. Evaluation uses plain cross entropy.

Train on the eight Wave 46 train documents and calibrate on `docs/w38b-i15-d52-kg-2hop-clean.md`. The held-out documents are `docs/w28-i48-beyond-window-landmark-swa.md` and `docs/w39-d41-bpe-long-horizon-tying.md`. Filter overlapping normalized paragraphs and sentences against train and dev and require zero remaining overlap. The held-out text is not read before the lock, so its byte count and references are not pinned here. The report states them from the run.

## Recall

Each seeded 177-token episode samples a uniform permutation of A–P. The first four letters are targets and the other twelve are decoys, so every letter is a target with probability 0.25. A target binding is `K:V` and a decoy binding is `K;V`. All values are W, X, Y or Z. The query is `?K`, and the scored token is one of the four value tokens. Two genuine revisions with differing stale values precede all current writes. Eighteen bound and twelve unbound value tokens compete for eight slots. Half the probes query a revised key. Every arm sees the identical token episodes. Score 128 balanced probes per seed and lag (16, 48, 80, 128). Beyond-window recall averages @48, @80 and @128. Latest-of-4, stale-of-4 and latest-of-2 pool the revised-key probes over lags. Ties favour the lower value index. Chance is 25% for four choices and 50% for two. Training uses an independent stream and lag jitter of ±4, ±8, ±8 and ±8.

## Training

All arms optimise recall CE (weight 1) and label-smoothed prose next-token CE (weight 2.5). Use Adam at 0.003, betas 0.9 and 0.999, epsilon 1e-8, bias correction disabled, 900 updates of eight recall episodes and twelve prose windows. The loss function takes no teacher argument. The soft bank must backpropagate to its write projections from these two terms alone.

## Freeze gates and lock

Dev seeds are 11, 22 and 33. Check all 66 untrained cells (11 seeds by six arms) and require all 264 four-choice lag counts to have accuracy strictly below 45%. Use seed 11 alone for trained calibration. Require at least one soft-KV arm at 55% beyond-window recall, every arm at least 0.50 BPB below the dev unigram and strictly below the dev bigram. The three-worker schedule estimate at nice 10 must fall in 900–1,500 s. Test exact zero future influence and streaming-logit error below 1e-5 for every arm at default initialization and after additive Gaussian noise with σ = 0.5.

The parity gate is evaluated in float64. In float32 the 0.995-retention recurrences amplify one-ulp differences across 177 steps, and the observed σ = 0.5 error reached 1.1e-5 to 4.9e-5 for several arms. Float64 removes rounding and shows that the sequence and streaming paths compute the same function. The report states float32 errors beside the float64 values.

The fresh held-out seeds are `9881001, 9881012, 9881023, 9881034, 9881045, 9881056, 9881067, 9881078`. A pickaxe scan of all refs found these literals only in the Swarm operations commit `35c3b55` that dispatched this wave, which names the range `9881001..9881078`. No experiment has used them. Freeze the code and evidence before acquiring `/var/tmp/tmt-w47b-d41-d52-bpe-tying-soft-kv/held_out_w47b.lock`. Create it exclusively with `O_EXCL|O_NOFOLLOW`, mode 0600, under a 0700 directory, fsync the file and directory, and read the held-out prose only in the process that owns the lock. There is one execution with three workers at nice 10 and no restart after lock acquisition. Journal one row per seed and arm and a terminal run metadata record.

## Paired contrasts and decisions

Use paired, two-sided Student t with n = 8, df = 7 and α = 0.05. One Holm family covers 72 tests (nine contrasts across eight recall outcomes). A second family covers nine prose BPB tests. Each difference is first arm minus second.

| First arm | Second arm | Purpose |
| --- | --- | --- |
| `gdn_soft_kv_tied_full` | `gdn_soft_kv_untied` | A: full tying at matched backbone |
| `gdn_soft_kv_tied_decoupled` | `gdn_soft_kv_untied` | A: decoupled tying at matched backbone |
| `gdn_soft_kv_tied_decoupled` | `gdn_soft_kv_tied_full` | A: decoupled versus full |
| `gdn_soft_kv_tied_decoupled_reinvested` | `gdn_soft_kv_untied` | B: reinvestment at matched total |
| `gdn_soft_kv_tied_decoupled_reinvested` | `gdn_soft_kv_tied_decoupled` | B: value of the reinvested backbone |
| `gdn_soft_kv_untied` | `pure_gdn_untied` | soft-KV benefit, untied |
| `gdn_soft_kv_tied_decoupled` | `pure_gdn_tied_decoupled` | soft-KV benefit, tied |
| `pure_gdn_tied_decoupled` | `pure_gdn_untied` | tying without a bank |
| `gdn_soft_kv_tied_decoupled_reinvested` | `pure_gdn_untied` | full system versus plain baseline |

Question A calls interference only when a tied arm's beyond-window difference to arm 3 is negative with Holm p < 0.05. It calls the tie preserving only when the whole 95% interval of that difference lies within ±10 percentage points, because non-significance at n = 8 is not equivalence. Otherwise A is inconclusive. Question B calls reinvestment a win only for a metric whose Holm p < 0.05 against arm 3: BPB lower, or beyond-window recall higher. Prose and recall are decided separately. Report every registered contrast regardless of outcome. Report a held-out joint pass for each arm: at least 55% beyond-window recall, at least 0.50 BPB gain over the unigram and a strict bigram gain.

## Frozen evidence

The first calibration at 1,100 updates and no label smoothing failed. Untied heads memorised the 24 KB training prose (dev BPB 4.30 and 4.34, above the bigram of 4.049), and the decoupled soft-KV arm stayed at 27.3% recall. Label smoothing 0.1 on the prose loss fixed both and is part of the frozen protocol for every arm. That first run's schedule estimate was 1,864 s, over the cap, and its reinvested arm (six blocks of width 69) took 240 s per cell. The frozen design uses three blocks of width 154 and 900 updates. It reaches 91.93% beyond-window recall for the best soft-KV arm, passes both quality gates and estimates 1,387.32 s. All 66 untrained cells passed, with a maximum of 37.50%.

| Arm | @16 | @48 | @80 | @128 | Beyond | BPB | Unigram gain | Bigram gain | Untrained dev max | Untrained held-out max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pure_gdn_untied` | 26.56% | 35.16% | 28.91% | 21.88% | 28.65% | 3.836536 | +0.988674 | +0.212059 | 32.81% | 35.16% |
| `pure_gdn_tied_decoupled` | 24.22% | 25.78% | 25.00% | 28.91% | 26.56% | 3.729567 | +1.095643 | +0.319028 | 30.47% | 30.47% |
| `gdn_soft_kv_untied` | 98.44% | 92.97% | 91.41% | 91.41% | 91.93% | 3.785045 | +1.040165 | +0.263551 | 30.47% | 37.50% |
| `gdn_soft_kv_tied_full` | 93.75% | 88.28% | 89.06% | 78.91% | 85.42% | 3.580417 | +1.244792 | +0.468178 | 32.81% | 35.16% |
| `gdn_soft_kv_tied_decoupled` | 91.41% | 82.81% | 85.94% | 79.69% | 82.81% | 3.824932 | +1.000278 | +0.223663 | 31.25% | 35.16% |
| `gdn_soft_kv_tied_decoupled_reinvested` | 92.97% | 90.62% | 92.19% | 88.28% | 90.36% | 3.796368 | +1.028842 | +0.252227 | 28.12% | 29.69% |

The dev prose has 3,455 bytes in 1,460 tokens across 11 paragraphs. Its unigram and bigram scores are 4.825210 and 4.048595 BPB.

Controls LF SHA-256 `d2e0e5413c938907f56f45cf72223bfbd273173437d7263aa24a3e25aff30919`

Dev LF SHA-256 `3b1128a8fe276e0c7350c303a65e9f716057082701f7a6c147cd91a47d9529b2`
