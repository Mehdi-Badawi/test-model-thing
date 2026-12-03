# Wave 30 (`R-W30-GROK-D41-PARTIAL-VOCAB-SPLIT-TYING-V2`) Held-Out Report

**Freeze commit:** `776c8b6904295880eee913f9056c7f175ab74004`
**Preregistration:** `docs/w30-d41-partial-vocab-split-tying-prereg.md`
**Held-out artifact (gitignored):** `runs/held_out_w30_d41_partial_vocab_split_tying.json`
**Lock:** `runs/held_out_w30_d41_partial_vocab_split_tying.lock` (`O_EXCL`, one attempt)
**Seeds:** `(28301, 28312, 28323, 28334, 28345)`, `df = 4`, `opt_step = 320` on every run
**Wall:** `3823.64 s`, `--workers 1`, `nice -n 10`
**Exact-choice mismatches:** `1 / 100` (seed `28301`, `bpe1025:tmt0x3+swa:tied_partial_vocab`, associative choice `64/64` vs exact `63/64`)

Intervals below are unadjusted **95% Paired CI** values (`ci95_low`, `ci95_high`). Holm-Bonferroni is reported only as `p_holm` inside each family of `m = 40`.

## Verdict

The preregistered primary criterion fails for both frozen partial-vocabulary arms. Untying the byte/control prefix does move `bpe1025:tmt0x3+swa` live recall, and one of those contrasts clears Holm. The arm that clears Holm misses the byte-BPB gate. The arm that keeps byte BPB at or under plain tying does not clear Holm.

| Gate | `tied_partial_vocab` (`K=256` / `64`) | `tied_partial_vocab_grad_decoupled` (same `K`, tail `alpha=0.25`) |
| --- | --- | --- |
| Recover `>= 50%` of the untied − plain live-recall gap on `bpe1025:tmt0x3+swa` | **Pass.** Recovery `85.47%` (`86.41%` vs plain `46.88%`, untied `93.12%`) | **Pass.** Recovery `71.62%` (`80.00%` vs plain `46.88%`) |
| That contrast has mean `> 0` and `p_holm < 0.05` (`m = 40`) | **Pass.** `+39.53 pp` on `5/5` seeds, `t_4 = +10.725`, `p_raw = 0.00043`, `p_holm = 0.01714`, 95% Paired CI `[+29.30, +49.77]` | **Fail.** `+33.12 pp` on `5/5` seeds, `t_4 = +4.121`, `p_raw = 0.01460`, `p_holm = 0.49643`, 95% Paired CI `[+10.81, +55.44]` |
| Mean `byte` prose BPB `<=` `tied_plain` on both byte panels | **Fail.** `+0.162` on `tmt0` (`4/5` seeds higher), `+0.105` on `tmt0x3+swa` (`5/5` seeds higher) | **Pass.** `−0.050` on `tmt0`, `−0.151` on `tmt0x3+swa` |
| `bpe1025` parameter savings `>= 30%` and lower param+opt MB than `untied` | **Pass.** `34.74%` / `32.58%`; `0.816` / `0.844` MB vs `1.250` / `1.251` | **Pass.** Same counts and the same footprint |

`tied_grad_decoupled` (`alpha = 0.25`, no adapter), the Wave 29 pick, recovers `29.39%` of the gap on this cohort (`60.47%` vs plain `46.88%`). That contrast is `+13.59 pp`, 95% Paired CI `[−0.54, +27.73]`, `t_4 = +2.670`, `p_raw = 0.05579`, `p_holm = 1`, `4/5` seeds. It is the same direction as Wave 29's `+11.25 pp` on a different seed set, and it is still not significant here.

## What was frozen

`tied_partial_vocab` keeps a dedicated output matrix on tokens `[0, K)` and shares `E[K:]` for the tail. `K = 256` on `bpe1025` (`75.02%` of the vocabulary still tied) and `K = 64` on `byte` (`75.10%` tied). The prefix is initialized as a detached copy of `E[:K]`. `tied_partial_vocab_grad_decoupled` uses the same split and scales only the tail backward by `0.25`. Neither arm adds an output bias or a residual adapter, so they have the same parameter count. `tied_grad_decoupled` is the unchanged Wave 29 arm, including its full-vocabulary bias. `tie_weights=False` and plain tying are unchanged. Wave 27, 28, and 29 files were not edited.

The prefix was not retuned. `K = 256` clears the `30%` savings floor and misses the Wave 29 `35%` floor (`34.74%` on `bpe1025:tmt0`, `32.58%` on `bpe1025:tmt0x3+swa`). Shrinking `K` to chase `35%` would have dropped the 256-token byte/control prefix this wave is about.

Dev, seeds `(11, 22, 33)` only, wall `3457 s`: the combined arm's live recall was `86.46%` (recovery `77.09%`, `3/3` seeds, `df = 2`, 95% Paired CI still covering zero) and its byte BPB means were under plain. The prefix-only arm was `71.88%` (recovery `45.81%`) and missed byte BPB on `byte:tmt0`. Those three seeds did not change the frozen constants.

## Held-out means

| Arm | `dim` | Params | Save % | Prose BPB | Live recall (`1h / 2h`, hop-1) | B8 / B32 tok/s | Param+opt MB | Train peak / B32 peak MB |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 | 0.00% | 2.503 ± 0.614 | 50.78% (55.0% / 46.6%, 16.9%) | 5,855 / 8,760 | 0.397 | 12.89 / 15.03 |
| `byte:tmt0:tied_plain` | 48 | 22,128 | 36.27% | 2.884 ± 0.209 | 45.62% (47.5% / 43.8%, 15.0%) | 6,860 / 9,213 | 0.253 | 12.87 / 15.04 |
| `byte:tmt0:tied_grad_decoupled` | 48 | 22,385 | 35.53% | 2.754 ± 0.314 | 51.72% (53.1% / 50.3%, 15.3%) | 6,931 / 8,925 | 0.256 | 12.82 / 14.89 |
| `byte:tmt0:tied_partial_vocab` | 48 | 25,200 | 27.42% | 3.046 ± 0.116 | 53.12% (55.9% / 50.3%, 15.6%) | 6,776 / 9,336 | 0.288 | 13.22 / 15.60 |
| `byte:tmt0:tied_partial_vocab_grad_decoupled` | 48 | 25,200 | 27.42% | 2.834 ± 0.326 | 55.94% (56.6% / 55.3%, 15.0%) | 7,090 / 9,636 | 0.288 | 13.23 / 15.56 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 | 0.00% | 2.537 ± 0.243 | 99.69% (99.7% / 99.7%, 99.4%) | 6,953 / 8,772 | 0.393 | 11.06 / 14.37 |
| `byte:tmt0x3+swa:tied_plain` | 40 | 23,792 | 30.69% | 2.869 ± 0.113 | 99.22% (100.0% / 98.4%, 99.7%) | 7,382 / 8,731 | 0.272 | 11.04 / 14.58 |
| `byte:tmt0x3+swa:tied_grad_decoupled` | 40 | 24,049 | 29.95% | 2.930 ± 0.177 | 99.69% (100.0% / 99.4%, 99.4%) | 7,354 / 8,859 | 0.275 | 10.88 / 14.44 |
| `byte:tmt0x3+swa:tied_partial_vocab` | 40 | 26,352 | 23.24% | 2.973 ± 0.091 | 98.75% (100.0% / 97.5%, 100.0%) | 6,645 / 9,118 | 0.302 | 11.38 / 15.24 |
| `byte:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 40 | 26,352 | 23.24% | 2.717 ± 0.159 | 99.69% (100.0% / 99.4%, 99.7%) | 7,515 / 9,165 | 0.302 | 11.28 / 15.27 |
| `bpe1025:tmt0:untied` | 48 | 109,217 | 0.00% | 1.057 ± 0.063 | 52.19% (55.6% / 48.8%, 20.9%) | 2,715 / 2,935 | 1.250 | 13.31 / 23.65 |
| `bpe1025:tmt0:tied_plain` | 48 | 58,992 | 45.99% | 1.007 ± 0.093 | 43.44% (45.0% / 41.9%, 13.1%) | 3,961 / 4,308 | 0.675 | 12.69 / 23.07 |
| `bpe1025:tmt0:tied_grad_decoupled` | 48 | 60,017 | 45.05% | 1.045 ± 0.110 | 51.72% (55.0% / 48.4%, 18.8%) | 3,633 / 4,127 | 0.687 | 12.63 / 23.27 |
| `bpe1025:tmt0:tied_partial_vocab` | 48 | 71,280 | 34.74% | 1.002 ± 0.075 | 52.03% (55.9% / 48.1%, 19.1%) | 3,168 / 3,494 | 0.816 | 15.14 / 29.71 |
| `bpe1025:tmt0:tied_partial_vocab_grad_decoupled` | 48 | 71,280 | 34.74% | 1.035 ± 0.096 | 51.41% (55.0% / 47.8%, 18.1%) | 3,078 / 3,464 | 0.816 | 15.20 / 29.66 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 | 0.00% | 1.065 ± 0.066 | 93.12% (99.1% / 87.2%, 85.9%) | 2,985 / 3,539 | 1.251 | 13.27 / 25.11 |
| `bpe1025:tmt0x3+swa:tied_plain` | 45 | 62,202 | 43.12% | 0.987 ± 0.069 | 46.88% (50.0% / 43.8%, 15.3%) | 3,291 / 3,791 | 0.712 | 12.83 / 24.86 |
| `bpe1025:tmt0x3+swa:tied_grad_decoupled` | 45 | 63,227 | 42.18% | 1.037 ± 0.055 | 60.47% (71.2% / 49.7%, 30.6%) | 3,276 / 3,680 | 0.724 | 12.76 / 24.65 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab` | 45 | 73,722 | 32.58% | 0.985 ± 0.075 | 86.41% (92.8% / 80.0%, 73.1%) | 3,276 / 3,827 | 0.844 | 15.79 / 31.65 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 45 | 73,722 | 32.58% | 1.003 ± 0.075 | 80.00% (86.9% / 73.1%, 65.6%) | 3,322 / 3,784 | 0.844 | 15.93 / 31.77 |

`bpe1025:tmt0x3+swa` live recall by seed (`plain / grad / partial / partial+grad / untied`): `28301` `63.3 / 76.6 / 100.0 / 100.0 / 93.0`, `28312` `46.1 / 68.0 / 81.2 / 49.2 / 98.4`, `28323` `50.8 / 57.0 / 100.0 / 97.7 / 84.4`, `28334` `47.7 / 46.9 / 94.5 / 79.7 / 90.6`, `28345` `26.6 / 53.9 / 56.2 / 73.4 / 99.2`. Prefix-only beats plain on every seed, and on `28301` and `28323` it also beats untied. The combined arm beats plain on every seed too, but seed `28312` (`49.2%` vs grad `68.0%`) is the one loss against gradient decoupling and is what widens that interval.

## Statistics

Two-sided paired Student-t, `df = 4`. Holm-Bonferroni within each metric family, `m = 40` (`4` panels × `10` arm pairs). Full tables are regenerated with `scripts/w30_d41_report.py`. Primary contrasts on `bpe1025:tmt0x3+swa` live recall:

| Comparison | Mean diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| plain − untied | −46.25 pp | [−67.57, −24.93] | −6.022 | 0.00383 | 0.14578 | 0/5/0 |
| grad − plain | +13.59 pp | [−0.54, +27.73] | +2.670 | 0.05579 | 1.00000 | 4/1/0 |
| partial − plain | +39.53 pp | [+29.30, +49.77] | +10.725 | 0.00043 | 0.01714 | 5/0/0 |
| partial+grad − plain | +33.12 pp | [+10.81, +55.44] | +4.121 | 0.01460 | 0.49643 | 5/0/0 |
| partial − grad | +25.94 pp | [+2.01, +49.86] | +3.010 | 0.03954 | 1.00000 | 5/0/0 |
| partial+grad − grad | +19.53 pp | [−8.93, +48.00] | +1.905 | 0.12947 | 1.00000 | 4/1/0 |

The plain-vs-untied drop is `−46.25 pp` (`93.12%` → `46.88%`). The unadjusted interval excludes zero. After Holm it does not (`p_holm = 0.146`). A `50%` recovery of that `46 pp` gap is about `+23 pp`. Both partial arms clear that point-estimate bar. Only the prefix-only arm clears the family-wise p-value, and that is the arm whose byte BPB gets worse.

Byte prose BPB versus `tied_plain`:

| Comparison | Mean diff | 95% Paired CI | `t_4` | `p_raw` | `p_holm` | W/L/T |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `byte:tmt0` partial − plain | +0.162 | [−0.027, +0.351] | +2.378 | 0.07612 | 1.00000 | 4/1/0 |
| `byte:tmt0` partial+grad − plain | −0.050 | [−0.502, +0.402] | −0.307 | 0.77417 | 1.00000 | 3/2/0 |
| `byte:tmt0x3+swa` partial − plain | +0.105 | [−0.012, +0.222] | +2.486 | 0.06778 | 1.00000 | 5/0/0 |
| `byte:tmt0x3+swa` partial+grad − plain | −0.151 | [−0.428, +0.125] | −1.518 | 0.20358 | 1.00000 | 1/4/0 |

The byte regressions are not Holm-significant. The gate is the mean, and the prefix-only means are higher on both panels. The combined arm's `byte:tmt0` mean is slightly under plain even though three seeds are higher. That mean still counts as a pass, and it is not a precise win (`p_holm = 1`).

Associative (1-hop) choice on the same panel, partial − plain, is `+42.81 pp`, 95% Paired CI `[+34.07, +51.55]`, `t_4 = +13.598`, `p_raw = 0.00017`, `p_holm = 0.00677`, `5/5`. Two-hop choice is `+36.25 pp`, 95% Paired CI `[+13.86, +58.64]`, `t_4 = +4.495`, `p_raw = 0.01086`, `p_holm = 0.391`, not significant under the same `m = 40`. Hop-1 means are `73.1%` partial, `65.6%` partial+grad, `30.6%` grad, `15.3%` plain, `85.9%` untied. The prefix split is carrying the multi-token answer more than the tail-only gradient scale is.

## Memory, throughput, and the tradeoff

Both partial arms stay under the untied AdamW footprint and above the `30%` `bpe1025` savings line. They do not match full tying. On `bpe1025:tmt0x3+swa`, train peak is `15.79` / `15.93` MB versus plain `12.83` MB and untied `13.27` MB (`+2.96` / `+3.10` MB vs plain, `p_holm < 0.00001`). B32 peak is about `+6.8` / `+6.9` MB versus plain. Those gaps have almost no seed variance because they are the extra `K · dim` output rows, not a noisy allocator effect. They are a real cost, and they are not a quality result.

`bpe1025:tmt0` B32 throughput stays above untied for every tied arm (`untied 2,935`, `partial 3,494`, `partial+grad 3,464`, `grad 4,127`, `plain 4,308` tok/s). Plain and grad versus untied are Holm-significant there (`+1,373` and `+1,192` tok/s). The partial arms give back some of that throughput because the prefix GEMM is no longer the shared embedding multiply. On the primary `bpe1025:tmt0x3+swa` panel, B32 means are close (`untied 3,539`, `plain 3,791`, `grad 3,680`, `partial 3,827`, `partial+grad 3,784`).

`bpe1025` prose BPB does not show a tying penalty on this cohort. Partial versus plain on `bpe1025:tmt0x3+swa` is `−0.001` (95% Paired CI `[−0.095, +0.092]`). The live-recall gap was not a bits-per-byte gap.

## Tests

Unit tests in `test/model/test_w30_partial_vocab_split_tying.py` are in the freeze. The full suite before the held-out run was `223 passed`, `0` failed, `0` skipped. The tests check:

- Prefix logits use `decoder.untied_prefix`. Tail logits match `E[K:]`. At initialization the split matches plain tying because the prefix is a copy of `E[:K]`.
- A decode-only loss leaves `E[:K]` at numerical zero. `E[K:]` scales with `alpha` (`0`, `0.25`, `1`). The prefix weight's gradient does not. An input token below `K` still produces an embedding gradient on that row only.
- `count()` matches `estimate_stack_params`. The shared tail is not a second parameter. An optional residual adapter is counted once. `alpha` is not a parameter.
- Checkpoint round-trip restores the prefix matrix, `untied_vocab_prefix`, and `tied_head_alpha` when it was set. The next train step matches. Suffix flips do not change earlier logits (`0.0`).
- Dev seeds `(11, 22, 33)` and held-out seeds are disjoint from each other and from the Wave 27 and Wave 29 held-out cohorts. A second `O_EXCL` lock open fails.

## Seed audit and digests

`git grep 28301` on `bce56a1e` is empty. The freeze commit is the first commit that names `(28301, 28312, 28323, 28334, 28345)`, as the planned cohort in the preregistration. This report is the first training of that cohort.

LF SHA-256 of the freeze blobs (`git show 776c8b6:<path>`, no CRLF):

| Path | SHA-256 |
| --- | --- |
| `src/tmt/model/model.py` | `aa4a370f25760adfc5a6f36a58f3c583c4898058ec5406190f0738f26fa9ed06` |
| `src/tmt/model/hybrid.py` | `f81267939a22ef9fbd3af91fb6e57954887c9aa22c9f8c938b6e478c7dc27de0` |
| `src/tmt/runtime/checkpoint.py` | `1a56a5ff158be089a47b2fc99e3fcb572f889a95bfd3036997f9e05927948db5` |
| `src/tmt/runtime/w30_partial_vocab_split_tying_benchmark.py` | `cb020dab49308ceb911d04902f5e10e4caafaf1f753fb49a2da97f12fd3eeaa8` |
| `test/model/test_w30_partial_vocab_split_tying.py` | `d176966d266db2f5472b0b37ddcc15379922a6e344307166d3359069351c16a7` |
| `scripts/w30_d41_digests.py` | `2167a4e96d09865c95350db488b1cc9a57d4d2a9fcf021ce7a88be0a489a0359` |
| `scripts/w30_d41_report.py` | `ee5910217202afbc7f03248fd0aeb22f04e159eb53eb8b80ddda4620ac3b08ae` |
| `docs/w30-d41-partial-vocab-split-tying-prereg.md` | `b7921f9b5d00fdc057d7f332f2c14f025abad4b4f9d99ac8ff91becc84fae465` |

## Reading

Giving the first `256` BPE tokens their own output rows closes most of the live-recall gap and, on this cohort, that contrast survives `m = 40`. It spends the savings down to `32.58%` on the primary architecture, raises the activation peak by a few megabytes, and it raises byte prose BPB on both byte panels. Scaling the tied tail's backward by `0.25` puts those byte means back under plain tying and still beats plain live recall on `5/5` seeds, but the paired interval is wide enough that Holm does not call it. The two fixes do not land in the same arm. Partial vocabulary tying is a real recall intervention at this budget. It is not yet a joint pass of the recall, byte-BPB, and family-wise gates.
