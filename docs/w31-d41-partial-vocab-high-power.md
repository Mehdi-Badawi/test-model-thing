# Wave 31 (`R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER`) Held-Out Report

**Freeze commit:** `9867406ece34422e05ad31efe01070f08357404e`
**Preregistration:** `docs/w31-d41-partial-vocab-high-power-prereg.md`
**Held-out artifact (gitignored):** `runs/held_out_w31_d41_partial_vocab_high_power.json`
**Lock:** `runs/held_out_w31_d41_partial_vocab_high_power.lock` (`O_EXCL`, one attempt)
**Seeds:** `(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)`, `n = 8`, `df = 7`, `opt_step = 320` on every run
**Wall:** `2484.58 s`, `--workers 2`, `nice -n 10`
**Exact-choice mismatches:** `1 / 128` (seed `28856`, `bpe1025:tmt0x3+swa:untied`, two-hop choice `29/64` vs exact `28/64`)

Intervals below are unadjusted **95% Paired CI** values (`ci95_low`, `ci95_high`). Holm-Bonferroni is applied only inside the preregistered confirmatory family of `m = 4`. Exploratory contrasts are unadjusted and are not part of that family.

## Verdict

Three of the four confirmatory gates pass. Both partial-vocabulary arms beat `tied_plain` on `bpe1025:tmt0x3+swa` live recall on `8/8` seeds, both clear Holm at `m = 4`, and both recover more than half of the untied − plain gap. On this cohort those means sit at or above untied, so the recovery ratios are above `100%`. The gradient arm also lowers `byte:tmt0x3+swa` prose BPB. It does not keep `byte:tmt0` prose BPB at or under plain tying. The preregistered family required all four gates, so the joint criterion fails.

| Gate | Result |
| --- | --- |
| `bpe1025:tmt0x3+swa` live recall, `tied_partial_vocab_grad_decoupled − tied_plain`: mean `> 0`, `p_holm < 0.05`, recovery `>= 50%` | **Pass.** `+30.37 pp` on `8/8` seeds, recovery `101.30%`, `t_7 = +6.137`, `p_raw = 0.00047`, `p_holm = 0.00189`, 95% Paired CI `[+18.67, +42.07]` |
| `bpe1025:tmt0x3+swa` live recall, `tied_partial_vocab − tied_plain`: same recall gate | **Pass.** `+42.77 pp` on `8/8` seeds, recovery `142.67%`, `t_7 = +5.987`, `p_raw = 0.00055`, `p_holm = 0.00189`, 95% Paired CI `[+25.88, +59.67]` |
| `byte:tmt0x3+swa` prose BPB, `tied_partial_vocab_grad_decoupled − tied_plain`: mean `<= 0` | **Pass.** `−0.245`, `7/8` seeds lower, `t_7 = −3.289`, `p_raw = 0.01333`, `p_holm = 0.02666`, 95% Paired CI `[−0.421, −0.069]` |
| `byte:tmt0` prose BPB, `tied_partial_vocab_grad_decoupled − tied_plain`: mean `<= 0` | **Fail.** `+0.049`, `5/8` seeds higher, `t_7 = +0.780`, `p_raw = 0.46113`, `p_holm = 0.46113`, 95% Paired CI `[−0.099, +0.196]` |

`bpe1025` parameter savings stay `34.74%` (`tmt0`) and `32.58%` (`tmt0x3+swa`). Param+opt MB on those arms is `0.816` / `0.844` versus untied `1.250` / `1.251`.

## What was frozen

Dev seeds `(11, 22, 33)` only, wall `1984.80 s`, `--workers 2`. `K_bpe` stayed `256`. `tied_partial_vocab` froze `K_byte = 32` because `K_byte = 0` and `32` were byte-safe and `32` had the lower byte-BPB delta sum (`−0.034` versus `0`). `K_byte = 64` missed byte safety on `byte:tmt0` (`+0.047`). That arm's dev live recall was `71.88%` (recovery `45.81%`) at every `K_byte`, under the held-out `50%` bar. The rule does not use that number to pick `K_byte`, because the `bpe1025` config does not contain it.

`tied_partial_vocab_grad_decoupled` froze `alpha = 0.15`, `K_byte = 64`. Three grid pairs were joint-eligible, all at `K_byte = 64`. `alpha = 0.15` had the highest dev recovery (`85.47%`, live `90.36%`, seeds `100.0 / 100.0 / 71.1`) and byte BPB under plain on both panels (`−0.213` / `−0.378`). `K_byte = 0` is full-vocabulary tying on byte: plain for the prefix arm, and `grad_decoupled` with its frozen output bias for the gradient arm, because `partial_vocab` rejects `K < 1`. Held-out trained only these two configurations, plus `untied` and `tied_plain`. Wave 27, 28, 29, and 30 files were not edited.

## Held-out means

| Arm | `dim` | Params | Save % | Prose BPB | Live recall (`1h / 2h`, hop-1) | B8 / B32 tok/s | Param+opt MB | Train peak / B32 peak MB |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| `byte:tmt0:untied` | 48 | 34,721 | 0.00% | 2.716 ± 0.414 | 46.19% (46.7% / 45.7%, 18.2%) | 5,549 / 8,302 | 0.397 | 12.82 / 15.00 |
| `byte:tmt0:tied_plain` | 48 | 22,128 | 36.27% | 3.019 ± 0.368 | 41.41% (39.6% / 43.2%, 16.0%) | 6,455 / 8,288 | 0.253 | 12.82 / 15.03 |
| `byte:tmt0:tied_partial_vocab` | 48 | 23,664 | 31.85% | 3.019 ± 0.368 | 41.41% (39.6% / 43.2%, 16.0%) | 6,172 / 8,140 | 0.271 | 13.15 / 15.75 |
| `byte:tmt0:tied_partial_vocab_grad_decoupled` | 48 | 25,200 | 27.42% | 3.067 ± 0.508 | 47.95% (49.2% / 46.7%, 17.0%) | 6,183 / 7,978 | 0.288 | 13.10 / 15.55 |
| `byte:tmt0x3+swa:untied` | 40 | 34,329 | 0.00% | 2.544 ± 0.308 | 99.61% (100.0% / 99.2%, 100.0%) | 5,836 / 7,258 | 0.393 | 11.00 / 14.51 |
| `byte:tmt0x3+swa:tied_plain` | 40 | 23,792 | 30.69% | 2.962 ± 0.249 | 96.00% (100.0% / 92.0%, 99.4%) | 6,143 / 7,753 | 0.272 | 10.86 / 14.55 |
| `byte:tmt0x3+swa:tied_partial_vocab` | 40 | 25,072 | 26.97% | 2.951 ± 0.206 | 95.80% (100.0% / 91.6%, 99.2%) | 6,298 / 7,788 | 0.287 | 11.31 / 15.20 |
| `byte:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 40 | 26,352 | 23.24% | 2.716 ± 0.226 | 98.54% (100.0% / 97.1%, 99.6%) | 6,901 / 8,574 | 0.302 | 11.22 / 15.27 |
| `bpe1025:tmt0:untied` | 48 | 109,217 | 0.00% | 1.083 ± 0.048 | 49.02% (50.0% / 48.0%, 19.1%) | 2,326 / 2,510 | 1.250 | 13.34 / 23.65 |
| `bpe1025:tmt0:tied_plain` | 48 | 58,992 | 45.99% | 0.999 ± 0.040 | 42.97% (43.2% / 42.8%, 15.4%) | 3,511 / 4,284 | 0.675 | 12.72 / 23.07 |
| `bpe1025:tmt0:tied_partial_vocab` | 48 | 71,280 | 34.74% | 0.996 ± 0.037 | 49.32% (49.6% / 49.0%, 18.9%) | 3,109 / 3,560 | 0.816 | 15.06 / 29.54 |
| `bpe1025:tmt0:tied_partial_vocab_grad_decoupled` | 48 | 71,280 | 34.74% | 1.030 ± 0.066 | 49.41% (50.0% / 48.8%, 20.5%) | 3,128 / 3,684 | 0.816 | 15.20 / 29.66 |
| `bpe1025:tmt0x3+swa:untied` | 45 | 109,352 | 0.00% | 1.085 ± 0.040 | 77.83% (88.3% / 67.4%, 61.1%) | 3,382 / 4,111 | 1.251 | 13.27 / 25.22 |
| `bpe1025:tmt0x3+swa:tied_plain` | 45 | 62,202 | 43.12% | 1.041 ± 0.052 | 47.85% (51.4% / 44.3%, 24.2%) | 3,536 / 4,048 | 0.712 | 12.83 / 24.86 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab` | 45 | 73,722 | 32.58% | 1.030 ± 0.058 | 90.62% (94.7% / 86.5%, 85.0%) | 3,474 / 3,922 | 0.844 | 15.79 / 31.64 |
| `bpe1025:tmt0x3+swa:tied_partial_vocab_grad_decoupled` | 45 | 73,722 | 32.58% | 1.077 ± 0.057 | 78.22% (91.4% / 65.0%, 58.2%) | 3,369 / 3,836 | 0.844 | 15.93 / 31.77 |

`bpe1025:tmt0x3+swa` live recall by seed (`plain / partial / grad / untied`): `28801` `35.2 / 98.4 / 78.1 / 70.3`, `28812` `82.8 / 97.7 / 97.7 / 100.0`, `28823` `38.3 / 91.4 / 57.8 / 64.8`, `28834` `47.7 / 55.5 / 63.3 / 82.0`, `28845` `46.9 / 99.2 / 93.0 / 99.2`, `28856` `41.4 / 88.3 / 77.3 / 53.9`, `28867` `41.4 / 98.4 / 62.5 / 75.0`, `28878` `49.2 / 96.1 / 96.1 / 77.3`. Prefix untying at `K_bpe = 256` is above plain on every seed and above untied on five seeds. The gradient arm is above plain on every seed. Seed `28834` is its low point (`63.3%` versus partial `55.5%` and untied `82.0%`).

Recovery uses `(live_candidate − live_plain) / (live_untied − live_plain)` on the eight-seed means. Untied is `77.83%` and plain is `47.85%`, a `29.98 pp` gap. Partial's `90.62%` is `12.79 pp` above untied, which is why recovery is `142.67%` rather than a fraction of the gap. The gradient arm's `78.22%` is `0.39 pp` above untied, recovery `101.30%`. The plain − untied drop itself is `−29.98 pp`, 95% Paired CI `[−40.19, −19.77]`, `t_7 = −6.945`, `p_raw = 0.00022` (exploratory).

## Statistics

Two-sided paired Student-t, `df = 7`. Holm-Bonferroni is computed on these four `p_raw` values only.

| Comparison | Mean diff | 95% Paired CI | `t_7` | `p_raw` | `p_holm` | W/L/T | Gate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| grad − plain, live recall | +30.37 pp | [+18.67, +42.07] | +6.137 | 0.00047 | 0.00189 | 8/0/0 | pass |
| partial − plain, live recall | +42.77 pp | [+25.88, +59.67] | +5.987 | 0.00055 | 0.00189 | 8/0/0 | pass |
| grad − plain, `byte:tmt0x3+swa` BPB | −0.245 | [−0.421, −0.069] | −3.289 | 0.01333 | 0.02666 | 1/7/0 | pass |
| grad − plain, `byte:tmt0` BPB | +0.049 | [−0.099, +0.196] | +0.780 | 0.46113 | 0.46113 | 5/3/0 | fail |

For BPB, a win is a higher value. The `byte:tmt0x3+swa` row's `1/7/0` is one seed worse and seven better. The `byte:tmt0` interval covers zero. The gate is the mean, and the mean is higher than plain. Dev had estimated `−0.213` on that panel at `alpha = 0.15`, `K_byte = 64`. That estimate did not hold on the held-out seeds.

`tied_partial_vocab` with `K_byte = 32` matches `tied_plain` live recall on `byte:tmt0` for `8/8` seeds (difference `0.00 pp`). Its byte BPB difference is dust (`−0.000`, `t_7 = −0.338`, `p_raw = 0.74560`). The 32-token byte prefix is not moving the byte probes. On `byte:tmt0x3+swa` the same arm is `−0.011` BPB versus plain (`p_raw = 0.67753`).

## Exploratory

These contrasts were not in the `m = 4` family. `p_raw` is unadjusted. Full tables are regenerated with `scripts/w31_d41_report.py`.

On `bpe1025:tmt0`, live recall versus plain is `+6.35 pp` for partial (`8/8`, `p_raw = 0.00061`) and `+6.45 pp` for the gradient arm (`8/8`, `p_raw = 0.00420`). Versus untied both are about `+0.3 pp` (`p_raw > 0.69`). The primary-panel gradient arm versus partial is `−12.40 pp`, 95% Paired CI `[−25.89, +1.08]`, `t_7 = −2.174`, `p_raw = 0.06618`, `1/5/2`. The smaller tail step that won the dev grid gives back some of the prefix-only recall.

Associative choice on `bpe1025:tmt0x3+swa`, partial − plain, is `+43.36 pp`, 95% Paired CI `[+23.96, +62.76]`, `t_7 = +5.286`, `p_raw = 0.00114`, `7/0/1`. Two-hop choice is `+42.19 pp`, 95% Paired CI `[+24.87, +59.50]`, `t_7 = +5.761`, `p_raw = 0.00069`, `7/0/1`. Hop-1 means on that panel are `85.0%` partial, `58.2%` grad, `24.2%` plain, `61.1%` untied.

`bpe1025` prose BPB does not show a tying penalty for the prefix arm. Partial − plain on `bpe1025:tmt0x3+swa` is `−0.011`, 95% Paired CI `[−0.064, +0.043]`. The gradient arm is `+0.036` versus plain on that panel (`p_raw = 0.17988`) and `+0.047` versus partial (`p_raw = 0.02101`).

Train peak on `bpe1025:tmt0x3+swa` is `15.79` / `15.93` MB for the two partial arms versus plain `12.83` MB and untied `13.27` MB. B32 peak is `31.64` / `31.77` MB versus plain `24.86` MB. That is the extra `K · dim` output rows. B32 throughput on `bpe1025:tmt0` stays above untied (`untied 2,510`, plain `4,284`, partial `3,560`, grad `3,684` tok/s). On the primary panel the B32 means are close (`untied 4,111`, plain `4,048`, partial `3,922`, grad `3,836`).

## Tests

Unit tests in `test/model/test_w31_d41_partial_vocab_high_power.py` are in the freeze. The full suite before the held-out run was `230 passed`, `0` failed, `0` skipped (`223` prior tests plus the Wave 31 tests). The tests check the seed split, the `32%` `bpe1025` savings floor at `K = 256`, the `K_byte = 0` full-vocabulary fallback, repeated and `--workers=` flags limited to `1..2`, the existing-output refusal, the second `O_EXCL` lock, the `m = 4` confirmatory family, and the selection rule against synthetic grids.

## Seed audit and digests

The freeze commit is the first commit that names `(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)`. This report is the first training of that cohort. Dev training used only `(11, 22, 33)`.

LF SHA-256 of the freeze blobs (`git show 9867406:<path>`, no CRLF):

| Path | SHA-256 |
| --- | --- |
| `src/tmt/runtime/w31_d41_partial_vocab_high_power.py` | `183a1cf743b5b8493822eac57a78c3f46dea2fa82677fdef9bb660ca81266a4c` |
| `scripts/w31_d41_run.py` | `c403c912e8c0ffd8a8fe49d8a743dcc7391d347dd759e68e9be5d5d24b84a85a` |
| `scripts/w31_d41_report.py` | `41c3a3dac3906e8f402ba06853989f195ee7528db1334f38df6ed2095647237c` |
| `test/model/test_w31_d41_partial_vocab_high_power.py` | `37f6d65ae7763be277a6657d1a9ee4ebb364c2c6f93341a0b49651ea30c4c6de` |

Plan SHA-256, from `plan_sha256()` at the freeze: `8b1e678ef9b810fd1c06f4aca56a017e5b304d045f98125be0321fb3aa66d9ec`.

## Reading

Raising the held-out cohort from `n = 5` to `n = 8` and cutting the confirmatory family from `m = 40` to `m = 4` is enough for both partial-vocabulary arms to clear the live-recall gate against plain tying. The prefix-only arm, now with a 32-token byte prefix instead of 64, is the stronger recall arm on this cohort and does not spend the `byte:tmt0` budget the way Wave 30's `K = 64` prefix did. The dev-chosen gradient scale `alpha = 0.15` with `K_byte = 64` also clears recall and improves `byte:tmt0x3+swa` BPB, and it misses the `byte:tmt0` mean. The two byte panels do not move together. Partial vocabulary tying at `K_bpe = 256` is a stable recall intervention at `32.58%` savings. The joint byte-BPB gate still fails for the gradient arm that was selected to protect it.
