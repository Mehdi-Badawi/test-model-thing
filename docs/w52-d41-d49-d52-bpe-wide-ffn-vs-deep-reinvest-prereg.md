# Wave 52 preregistration · D#41 × D#49 × D#52

Wave 52 starts at 52-topic Showcase commit `3c28e2cd7ab53fa3931715945b63bc4e272bfb97`. The audit recorded in ops commit `676911c797cec6a1af1c6c162d00546f68346185` rated that revision APPROVED 9.5/10 with 2,347 VPS Linux CPU tests passing. Wave 47B's deep reinvestment reached 53.68% beyond-window recall and collapsed on four of eight seeds. Wave 49's stabilised stack reached 66.51%, collapsed on two of ten seeds, and gained 0.1801 BPB against untied soft KV (3.3845 BPB, Holm p = 0.0002). Wave 52 asks whether reinvesting the same tying savings in one wider block improves recall while keeping the prose gain. The implementation follows the BPE, ResHead and Hadamard soft-KV reference inspected with `git show` at Wave 49 commit `624264bc876c85f5acf1d232f7d7a06180960943`.

## Arms

All six arms have embedding and residual width 14 and the same 1,025-token vocabulary. The untied outputs start from a copy of the embedding and train independently. Each ResHead uses the shared embedding without gradient scaling and a rank-four residual adapter. Given the final LayerNorm output h, its logits are `(rms_norm(h) * gain + (h @ U) @ V) @ E.T + bias`. Gain starts at one, bias and V start at zero, and U starts Gaussian with scale 1/√14.

| Arm | GDN stack and feed-forward design | Total | Backbone | Soft-KV bytes | Other recurrent bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| `pure_gdn_untied` | 2 rank-7 blocks, compact SiLU FFN | 31,087 | 1,334 | 0 | 448 |
| `gdn_soft_kv_untied` | 1 rank-5 block, compact SiLU FFN | 31,072 | 1,319 | 728 | 156 |
| `gdn_soft_kv_tied_reshead_base` | 1 rank-5 block, compact SiLU FFN | 16,848 | 1,319 | 728 | 156 |
| `gdn_soft_kv_tied_reshead_reinvest_deep` | 3 rank-7 blocks, 154-wide SiLU MLP per block | 30,992 | 15,463 | 728 | 644 |
| `gdn_soft_kv_tied_reshead_reinvest_wide_ffn` | 1 rank-5 block, 497-wide SiLU MLP | 31,051 | 15,522 | 728 | 156 |
| `gdn_soft_kv_tied_reshead_reinvest_wide_gdn` | 1 block, 49 independent rank-5 delta heads, compact SiLU FFN | 31,056 | 15,527 | 728 | 4,956 |

The compact ResHead exactly matches Wave 49's 16,848 parameters. It saves 14,224 parameters against untied soft KV. Deep, wide FFN and wide GDN spend 14,144, 14,203 and 14,208 parameters of those savings. The maximum total spread across the five large arms is (31,087 − 30,992) / 30,992 = 0.307%, inside the 1.5% cap. Deep retains Wave 49's RMSNorm, zero-initialised residual outputs and 1/√3 residual scale. The shallow arms use LayerNorm. Wide GDN expands the recurrent/projection width from 5 to 245 with independent delta heads and the existing GDN head-wise retention schedule. This comparison tests the specified architecture packages. The deep arm also differs in normalisation and initialisation, and the many-head GDN changes state size and retention along with width.

The five soft-KV arms share the Wave 49 lexical read/write path in parallel with the GDN stack. It has eight slots and ten-dimensional keys and values. Its learned softplus temperature starts at 4. A sigmoid gate with offset −1.2 and a softmax over fixed padded Sylvester H8 anchors assign a fractional write to each slot. Reads attend to the bank before the current write. The model receives the same recall and prose loss arguments on **all six arms**, with zero auxiliary labels and no salience, role, address or write loss. Relative throughputs measure stateful token-at-a-time inference over 256 prose tokens with per-token synchronisation, excluding model construction and one warm-up step. State bytes are persistent float32 tensors, excluding temporary tensors and model weights.

## Data and scoring

Token IDs 0–255 are bytes, 256 is the stop/boundary token and 257–1,024 represent 768 real BPE merges. The tokenizer fits once on eligible paragraphs from the eight training documents in the runner, pinned at the Showcase commit. It splits optional-space letter, digit and symbol runs, plus whitespace. Merges use maximum frequency, with ties broken by the lexicographically smaller token-ID pair. A–P, W–Z, and the three protocol markers `:`, `;`, `?` must remain single bytes under any merge. The training-only BPE merge SHA-256 is `7ea85415fbd9650b47b04fd9baa925bd5c6ba2abb9a1da48f18f165fcdb021b0`.

Dev prose is `docs/w38b-i15-d52-kg-2hop-clean.md`. Held-out prose uses `docs/w39-d41-bpe-long-horizon-tying.md` and `docs/w28-i48-beyond-window-landmark-swa.md`, in that order. Reject source reuse. Strip fenced blocks and markdown links, normalise eligible prose paragraphs, and remove any held-out paragraph with a case-folded paragraph containment or exact sentence match against train, dev or a previously accepted scoring document. Both held-out documents must retain eligible prose. Prefix each scoring paragraph with token 256 and include its final LF in the scored bytes. BPB is total token NLL divided by ln 2 and the number of raw UTF-8 bytes. Add-0.5 byte unigram and byte bigram references fit only on training prose and score those same bytes.

Each 177-token episode randomly assigns four target keys and twelve decoy keys over A–P. Two genuine stale writes precede all current bindings. Values are W–Z. Eighteen bound and twelve unbound value tokens compete for eight slots. Half the probes query revised keys. Every arm sees the same 128 balanced probes per seed at each lag (16, 48, 80, 128). Report all four lags and their beyond-window average across 48, 80 and 128. Report latest-of-four, stale-of-four and latest-of-two across the 256 revised probes per seed. Ties favor the lower value index. Chance is 25% for four choices and 50% for two.

**Delimiter cue.** Targets use `K:V` and decoys use `K;V`. The input delimiter can reveal relevance, even with no auxiliary supervision. Wave 48 and Wave 51 are matched-delimiter controls where both roles use a colon. They contextualise absolute recall and are neither scoring inputs nor additional comparators in the Wave 52 tests. Wave 52 uses the same cue in every arm. The measured effects apply to this cue-bearing task.

## Training and pre-freeze gates

The trained dev seeds are 11, 22 and 33. The held-out seeds are 9941001, 9941012, 9941023, 9941034, 9941045, 9941056, 9941067 and 9941078. A read-only `git log --all -G` pickaxe across the workspace refs and across the local agent-operations cache at `1f92d19dde0c57f60ea70285245d196d88a52d26` returned zero commits for the cohort. The 78 pre-training controls are 18 primary dev cells, 48 controls on the fixed held-out seed initialisations, and 12 additional dev cells on seeds 11 and 22 with independent probe streams. Controls never optimise parameters or score held-out prose. Every untrained lag accuracy must be strictly below 45%.

Train with Adam at 0.003 (betas 0.9 and 0.999, epsilon 1e-8, bias correction off). Each update trains eight recall episodes and twelve 24-token prose excerpts. Recall cross entropy has weight 3, prose next-token cross entropy has weight 2.5 and label smoothing 0.1. Recall train lags jitter by ±4/8/8/8 tokens, and the training and scoring streams use disjoint RNG namespaces carried forward from Wave 49. The two width arms use the same episode stream and update budget as all comparators. During recall training the final GDN block and KV bank reduce the same affine tree to the scored query position. Tests compare final logits and parameter gradients with the full-sequence path at 1, 18 and 177 tokens on every arm. Evaluation retains the full-sequence path, and prose training scores its full excerpts.

Before freeze, every one of the 18 trained dev cells must beat the dev byte bigram. From mean dev wall time per arm, project dispatch of the 48 registered cells to two workers, giving each new cell to the earliest idle worker. Dispatch all eight seeds in order for wide GDN, then for deep, wide FFN, compact ResHead, untied soft KV and pure GDN. Grouping the costly arms first lets the final short cells fill any gap between workers. Cell seeds, losses and data are fixed per arm, and metrics pair seeds regardless of execution order. Both the observed dev wall and the projected held-out makespan must be ≤ 2,400 s with `nice -n 10`. The real held-out command also has a 2,400 s external timeout. Dev recall is recorded on every seed without gating the held-out recall question.

At seed 11, probe all 177 positions of both sequence and streaming paths with the mixed raw/BPE parity stream. Repeat at initialisation and after additive parameter noise σ = 0.5. Perturb suffixes at positions 1, 29, 59, 88 and 176 and demand exactly 0.0 change in every earlier logit. On Host R MLX CPU 0.32.5 require float64 max absolute streaming drift of exactly 0.0, with float32 tolerances of 1e-5 at initialisation and 1e-3 with noise. These boundaries apply to the registered inputs, dtype and CPU build. Both targeted umask suites must pass. Full Linux CPU verification is deferred to VPS audit. The WSL1 optimiser-trace quirk reproduced on Showcase `3c28e2c` in `test/model/test_model.py::test_optimizer_traces_once`, which advanced 20 steps and observed 20 calls to `apply_gradients` against the test's limit of two.

## Registered analyses

Use the eight held-out seeds as paired replicates. Report paired two-sided Student t with df = 7, unadjusted 95% CI, and Holm-adjusted p-values. The recall family contains all eight recall outcomes for each contrast (88 tests). The prose family contains the 11 BPB contrasts. Each difference is first minus second. Report every registered result and the eight per-seed beyond-window and BPB values for every arm.

| Left | Right |
| --- | --- |
| Wide FFN | Deep |
| Wide GDN | Deep |
| Wide FFN | Wide GDN |
| Wide FFN | Untied soft KV |
| Wide GDN | Untied soft KV |
| Deep | Untied soft KV |
| Wide FFN | Compact ResHead |
| Wide GDN | Compact ResHead |
| Deep | Compact ResHead |
| Compact ResHead | Untied soft KV |
| Untied soft KV | Pure untied GDN |

**Q1.** Each wide arm passes the recall criterion if it averages at least 80% beyond-window, records fewer seeds below 40% than deep, and has a nonnegative mean recall difference against deep. It passes the prose criterion if its BPB is lower than untied soft KV with Holm p < 0.05. Matching or beating compact ResHead means nonnegative beyond-window and nonpositive BPB point differences, with the paired intervals reported. The throughput criterion is a strictly higher aggregate tok/s than deep. Report each criterion and the joint result. For inferential metric wins, require a Holm-adjusted p < 0.05 and a favorable sign. A point match is descriptive.

**Q2.** Compare wide FFN with wide GDN, and each with compact ResHead, on beyond-window recall, BPB, collapse count and tok/s. Treat collapse counts and throughput as descriptive. A seed collapses when its beyond-window average is strictly below 40%; a count of zero is admissible for any arm.

## Lock and audit

Freeze exactly five additions in one direct child of the pinned Showcase commit with the prescribed Mehdi-Badawi identity. The sixth addition is the report after the independent audit. Run one held-out execution, two workers, Host R WSL1 CPU, using `/root/tmt-venv-cpu/bin/python`, at `nice -n 10`. Pin a fresh 0700 root in `/var/tmp/tmt-w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest`, create an exclusive 0600 lock using `O_EXCL|O_NOFOLLOW`, fsync it and the directory, and only then read held-out prose. Never restart after lock acquisition. Journal each completed seed/arm cell and a terminal metadata row. Audit in another process, rechecking split manifests, overlap exclusions, baselines, all BPE fields by deterministic refit, fixed counts, bounds and the freeze pins. Independently rebuild the JSON byte-for-byte and compare Student-t and Holm probabilities with independent integration at absolute tolerance below 1e-12.

In a clean Linux checkout of the freeze, the locked invocation uses the already-pinned Day 1 artifacts. `dev_file` is the final dev artifact path, and the root and lock paths are reserved for the single held-out execution.

```bash
umask 0077
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_cpu=/root/tmt-venv-cpu/bin/python
runner=scripts/run_w52_bpe_wide_ffn_vs_deep_reinvest.py
wave_root=/var/tmp/tmt-w52-d41-d49-d52-bpe-wide-ffn-vs-deep-reinvest
timeout --kill-after=5s 2400s nice -n 10 "$python_cpu" "$runner" --mode held-out \
  --workers 2 --freeze "$(git rev-parse HEAD)" --lock "$wave_root/held_out_w52.lock" \
  --controls /var/tmp/tmt-w52-day1/controls.json --dev-artifact "$dev_file" --out "$wave_root/held_out.json"
"$python_cpu" "$runner" --mode audit
```

## Frozen Day 1 evidence

The first dev attempt used 650 updates and the full sequence graph for recall training. It was stopped before publication when the wide-GDN cost threatened the held-out wall limit. The completed timings logged before termination were:

| Seed | Pure GDN | Untied soft KV | Compact ResHead | Deep | Wide FFN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 60.71 s | 62.14 s | 68.13 s | 160.39 s | 120.00 s |
| 22 | 53.54 s | 50.32 s | 55.44 s | — | — |

Unfinished cells produced no calibration scores. A synthetic comparison with model seed 11 and random input seed 17, using eight 177-token recall rows and twelve 24-token prose excerpts, gave identical scalar loss on all six arms and a maximum gradient difference of 2.39e-7 between the full sequence and final-position reductions. It timed forward plus gradient only, with no optimiser steps. Wide-GDN time fell from 0.746 to 0.543 s per call. The next dev attempt used the final-position training path and 500 updates to leave margin for the two-worker budget. The initialisation, evaluation path and architecture stayed fixed, so the pinned controls apply to both attempts.

The final targeted file passed **116 tests under umask 0077** in 40.50 s and **116 under umask 0022** in 37.87 s. The restrictive-mask regression ran with a non-root effective UID after preparing its temporary parent. Invocation used Python 3.14.4 with `-m pytest -q -p no:cacheprovider test/runtime/test_w52_bpe_wide_ffn_vs_deep_reinvest.py`.

The completed 500-update dev run used the original projection in seed-by-arm order (2,353.74 s, unmodified artifact LF SHA-256 `7a73407cec436106541d5bc40555deafb95868977fb03f4995fb6a8e5bf35aae`). Before freeze, only the derived runtime projection was recomputed on the same recorded rows for the grouped queue. No model was retrained for the dispatch change. All dev loss, recall, BPB and timing observations are from the original 18 cells.

- 500 updates, dev wall 968.08 s, projected held-out wall 2216.53 s, bigram gate pass, evidence SHA-256 `ed70631956f2c190063ef25e1bb8a6ef3ec541a30de8d5d3bba717cd0ff81918`.

Frozen budget is **500 updates**. The primary dev, repeat dev and held-out untrained maxima were 32.81%, 32.03%, 33.59%. Overall maximum was 33.59%. Dev unigram and bigram were 4.825210 and 4.048595 BPB across 3,455 bytes and 1,460 BPE tokens.

| Updates | Arm | Recall 11 / 22 / 33 | BPB 11 / 22 / 33 | Wall s 11 / 22 / 33 |
| --- | --- | --- | --- | --- |
| 500 | Pure GDN | 23.96% / 21.88% / 23.96% | 3.743309 / 3.657641 / 3.539240 | 39.11 / 32.27 / 40.02 |
| 500 | Untied soft KV | 83.33% / 80.73% / 55.73% | 3.623149 / 3.584400 / 3.599110 | 35.83 / 34.87 / 36.91 |
| 500 | Compact ResHead | 89.84% / 89.58% / 85.42% | 3.610968 / 3.598025 / 3.583786 | 41.96 / 38.70 / 36.99 |
| 500 | Deep | 40.62% / 30.47% / 84.11% | 3.545769 / 3.486343 / 3.460944 | 104.71 / 97.23 / 98.30 |
| 500 | Wide FFN | 25.78% / 25.26% / 27.08% | 3.491367 / 3.538060 / 3.566612 | 51.87 / 49.90 / 50.89 |
| 500 | Wide GDN | 22.14% / 24.74% / 24.22% | 3.782237 / 3.830715 / 3.752770 | 294.08 / 297.88 / 280.88 |

| Arm | Float32 init | Float32 noise | Float64 init | Float64 noise | Future |
| --- | --- | --- | --- | --- | --- |
| Compact ResHead | 3.57628e-07 | 9.53674e-06 | 0 | 0 | 0 |
| Deep | 2.68221e-07 | 1.81198e-05 | 0 | 0 | 0 |
| Wide FFN | 6.10948e-07 | 1.14441e-05 | 0 | 0 | 0 |
| Wide GDN | 4.47035e-07 | 1.14441e-05 | 0 | 0 | 0 |
| Untied soft KV | 3.72529e-07 | 3.8147e-06 | 0 | 0 | 0 |
| Pure GDN | 6.55651e-07 | 1.0252e-05 | 0 | 0 | 0 |

Controls LF SHA-256 `00a5d3ad9dbf53ca6184ff67c136c885d22cb7c3d424ed465a930af8845d0775`

Dev LF SHA-256 `ed70631956f2c190063ef25e1bb8a6ef3ec541a30de8d5d3bba717cd0ff81918`
