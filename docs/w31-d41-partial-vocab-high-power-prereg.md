# Wave 31 (`R-W31-GROK-D41-PARTIAL-VOCAB-HIGH-POWER`) Preregistration

**Base commit:** `c75d712272640ecdc3b907e73cc611adb598cb29` (Wave 30 held-out report). Wave 27/28/29/30 model, benchmark, script, test, prereg, and report files are not edited.
**Branch:** `feat/w31-d41-partial-vocab-high-power`
**Dev seeds (calibration only):** `(11, 22, 33)`
**Held-out seeds (single locked run, not used for selection):** `(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)`
**Atomic lock path:** `runs/held_out_w31_d41_partial_vocab_high_power.lock`
**Held-out output artifact (gitignored):** `runs/held_out_w31_d41_partial_vocab_high_power.json`
**Dev artifact (gitignored):** `runs/dev_w31_d41_partial_vocab_high_power.json`
**Plan SHA-256:** `8b1e678ef9b810fd1c06f4aca56a017e5b304d045f98125be0321fb3aa66d9ec`

This file is the selection protocol. `K_bpe = 256` is not swept. Dev quality measurements are appended in section 4 before the freeze commit, and that commit freezes one `K_byte` for `tied_partial_vocab` and one `(alpha, K_byte)` for `tied_partial_vocab_grad_decoupled` as the `W31Hyperparams` defaults. Held-out seeds are not read, trained, or summarized until after that commit.

## 1. Research Objective

Wave 30 (`c75d7122`) showed that `tied_partial_vocab` (`K = 256` on `bpe1025`, `K = 64` on `byte`) recovered `85.47%` of the `bpe1025:tmt0x3+swa` live-recall gap (`+39.53 pp`, `p_holm = 0.01714` inside `m = 40`) and degraded byte prose BPB (`+0.162` on `byte:tmt0`, `+0.105` on `byte:tmt0x3+swa`). `tied_partial_vocab_grad_decoupled` (same `K`, tail `alpha = 0.25`) kept byte prose BPB under plain tying (`−0.050` / `−0.151`) and recovered `71.62%` of the gap (`+33.12 pp`, `5/5` seeds, `p_raw = 0.01460`) but missed Holm (`p_holm = 0.49643`) because `n = 5`, `df = 4`, against `m = 40`.

Wave 31 keeps the `bpe1025` prefix at `K = 256` so both `bpe1025` arches stay at or above `32%` parameter savings. It uses the dev seeds only to choose the byte prefix, and the tail gradient scale on the gradient arm, then retests the frozen arms at `n = 8`, `df = 7`, inside a confirmatory family of `m = 4`.

## 2. Formulations

Let `h` be the pre-head hidden state and `E` the token embedding. `K_bpe = 256` on `bpe1025`. `K_byte` is the byte prefix. `alpha` is a Python float, not a parameter. The frozen model rejects `partial_vocab` unless `1 <= K < vocab`, so `K_byte = 0` is full-vocabulary tying on the byte regime: `tied_head_mode='plain'` for `tied_partial_vocab`, and `tied_head_mode='grad_decoupled'` (including that mode's frozen output bias of shape `(V,)`) for `tied_partial_vocab_grad_decoupled`. `K_byte in {32, 64}` uses `partial_vocab`.

1. **`untied`:** `tie_weights=False`. Separate linear head.
2. **`tied_plain`:** `tie_weights=True`, `tied_head_mode='plain'`. Logits are `h E^T`.
3. **`tied_partial_vocab`:** `K_bpe = 256`. On byte, `K_byte = 0` is plain tying and `K_byte > 0` is `concat(h W_prefix^T, h E[K:]^T)` with tail backward scale `1`. No output bias and no residual adapter on the partial-vocab path.
4. **`tied_partial_vocab_grad_decoupled`:** the same split when `K > 0`, with tail backward `alpha * E[K:] + (1 - alpha) * stop_gradient(E[K:])`. Forward tail value is still `E[K:]`. When `K_byte = 0`, byte logits use full-vocabulary gradient decoupling at the same `alpha`.

`count()` / `estimate_stack_params` add `K * dim` for an untied prefix. The shared tail is not added again. `alpha` is not a parameter. Full-vocabulary `grad_decoupled` still adds the existing bias of shape `(V,)`.

Confirmatory formulas, also hashed in the plan digest:

- `d_i = metric(candidate, seed_i) - metric(baseline, seed_i)`
- `mean = sum(d_i) / n`, `df = n - 1`
- `sd = sqrt(sum((d_i - mean)^2) / (n - 1))`, `se = sd / sqrt(n)`, `t = mean / se`
- Two-sided Student-t `p_raw` on `df`
- `95% Paired CI = mean ± t_crit(0.05, df) * se` (unadjusted; not a Holm interval)
- Holm-Bonferroni inside the `m = 4` confirmatory family only: sort `p_raw` ascending and set `p_(k) = min(1, max running, p_raw * (m - k + 1))` at `alpha = 0.05`
- `recovery = (live_candidate - live_tied_plain) / (live_untied - live_tied_plain)` on `bpe1025:tmt0x3+swa` means
- Recall gate: `mean_diff > 0` and `p_holm < 0.05` and `recovery >= 0.50`
- Byte gate: `mean_diff <= 0` on prose BPB (`candidate - tied_plain`). The paired test is inside the same Holm family; the decision is the mean.

## 3. Parameter Budget

`K_bpe = 256` is fixed. The hard gate is `min_bpe_param_savings_pct = 0.32` and `min_tied_vocab_fraction = 0.75` whenever `K > 0`. `K_byte = 0` ties `100%` of the byte vocabulary. `K_byte = 32` ties `(257 - 32) / 257 = 87.55%`. `K_byte = 64` ties `75.10%`. The `bpe1025` partial arms at `K = 256` are the Wave 30 counts: `34.74%` savings on `tmt0` (`71,280` vs `109,217`) and `32.58%` on `tmt0x3+swa` (`73,722` vs `109,352`), with `75.02%` of the vocabulary tied. Those counts do not depend on `alpha` or `K_byte`. A `K_byte = 0` gradient arm on byte uses `grad_decoupled` and therefore includes the byte bias (`V = 257` extra parameters versus plain tying).

## 4. Dev Protocol

Seeds `(11, 22, 33)` only. `opt_step = 320`. Same data pipeline as Wave 27. The dev run is a calibration grid, not the held-out matrix.

`tied_partial_vocab` varies only `K_byte in {0, 32, 64}`. `bpe1025` is trained once and reused across that grid, because `K_byte` does not enter the `bpe1025` config. `K_byte = 0` on byte is the `tied_plain` byte run, not a second training.

`tied_partial_vocab_grad_decoupled` varies `alpha in {0.15, 0.25, 0.40}` and `K_byte in {0, 32, 64}`. `bpe1025` is trained once per `alpha`. Byte is trained for every pair, including `K_byte = 0`.

Baselines `untied` and `tied_plain` are trained once on all four panels.

### 4.1 Selection rule

On DEV_SEEDS only, K_bpe stays 256. tied_partial_vocab chooses K_byte in {0, 32, 64} (no tail alpha). A K_byte is eligible when both bpe1025 arches save at least 32% of untied parameters and mean byte prose BPB is <= tied_plain on both byte panels. Among eligible K_byte values, minimize the sum of (byte BPB - tied_plain BPB) over the two byte panels, then take the smaller K_byte. If none are eligible, apply that same order to every savings-ok K_byte and record a fallback. tied_partial_vocab_grad_decoupled chooses (alpha, K_byte) from alpha in {0.15, 0.25, 0.40} and the same K_byte grid. A pair is joint-eligible when savings stay at least 32% on both bpe1025 arches, bpe1025:tmt0x3+swa live-recall recovery versus untied - tied_plain is at least 0.50, and both byte BPB means are <= tied_plain. Among joint-eligible pairs, maximize recovery, then minimize the byte-BPB delta sum, then minimize |alpha - 0.25|, then take the smaller K_byte. If none are joint-eligible, keep savings-ok pairs that are byte-safe and maximize recovery, then minimize the byte-BPB delta sum, then |alpha - 0.25|, then smaller K_byte. If none are byte-safe, prefer recovery at least 0.50, then the smaller byte-BPB delta sum, then higher recovery, then |alpha - 0.25|, then smaller K_byte. K_byte = 0 is full-vocabulary tying on byte (plain for tied_partial_vocab; grad_decoupled, including its frozen output bias, for the gradient arm) because partial_vocab rejects K < 1. Held-out trains only the single chosen configuration of each arm.

The rule is applied by `select_partial_k_byte` and `select_grad_config`. It is not revised after the dev measurements below are filled in.

### 4.2 Dev measurements

Wall `1984.80 s`, `--workers 2`, `nice -n 10`. No held-out seed was trained. Baselines on `bpe1025:tmt0x3+swa` match the Wave 30 dev table: untied live `97.14%`, tied_plain live `50.52%`. Per seed (`11 / 22 / 33`): untied `91.4 / 100.0 / 100.0`, plain `57.8 / 46.1 / 47.7`.

`bpe1025` live recall does not depend on `K_byte`. `tied_partial_vocab` is `71.88%` on every `K_byte` (recovery `45.81%`, seeds `100.0 / 71.9 / 43.8`). That recovery is under the held-out `50%` bar. The selection rule does not use it to choose `K_byte`, because it is the same for every byte prefix. `tied_partial_vocab_grad_decoupled` live recall depends on `alpha` only: `90.36%` at `0.15` (recovery `85.47%`, seeds `100.0 / 100.0 / 71.1`), `86.46%` at `0.25` (recovery `77.09%`), `85.42%` at `0.40` (recovery `74.86%`).

| K_byte | Live recall | Recovery | `byte:tmt0` ΔBPB | `byte:tmt0x3+swa` ΔBPB | Byte-safe |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 71.88% | 45.81% | +0.000 | +0.000 | yes |
| 32 | 71.88% | 45.81% | −0.000 | −0.034 | yes |
| 64 | 71.88% | 45.81% | +0.047 | −0.205 | no |

`K_byte = 0` and `K_byte = 32` are eligible. The delta sum is `0` versus `−0.034`, so the rule freezes `K_byte = 32`. `K_byte = 64` misses byte safety on `byte:tmt0` (`+0.047`), the same direction as Wave 30.

| alpha | K_byte | Live recall | Recovery | `byte:tmt0` ΔBPB | `byte:tmt0x3+swa` ΔBPB | Byte-safe |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.15 | 0 | 90.36% | 85.47% | +0.197 | −0.163 | no |
| 0.15 | 32 | 90.36% | 85.47% | +0.191 | −0.299 | no |
| 0.15 | 64 | 90.36% | 85.47% | −0.213 | −0.378 | yes |
| 0.25 | 0 | 86.46% | 77.09% | +0.119 | −0.230 | no |
| 0.25 | 32 | 86.46% | 77.09% | +0.111 | −0.116 | no |
| 0.25 | 64 | 86.46% | 77.09% | −0.079 | −0.243 | yes |
| 0.40 | 0 | 85.42% | 74.86% | +0.131 | −0.214 | no |
| 0.40 | 32 | 85.42% | 74.86% | +0.118 | −0.112 | no |
| 0.40 | 64 | 85.42% | 74.86% | −0.014 | −0.317 | yes |

Three pairs are joint-eligible, all at `K_byte = 64`. The highest recovery is `alpha = 0.15` (`85.47%`), with byte BPB `2.667` versus plain `2.879` on `byte:tmt0` (`−0.213`) and `2.563` versus `2.941` on `byte:tmt0x3+swa` (`−0.378`). `bpe1025` savings at `K = 256` are `34.74%` (`tmt0`) and `32.58%` (`tmt0x3+swa`) for both frozen arms. `n_joint = 3`. No fallback.

### 4.3 Frozen hyperparameters (`W31Hyperparams`)

Held-out mode accepts only this object.

- `bpe_untied_prefix = 256`
- `partial_byte_prefix = 32`
- `grad_alpha = 0.15`
- `grad_byte_prefix = 64`
- `min_bpe_param_savings_pct = 0.32`
- `min_tied_vocab_fraction = 0.75`
- Inherited schedule: `updates = 320` (`opt_step = 320`), Wave 27 batch, LR, and B8/B32 throughput measurement

Dev limit, recorded before held-out: the partial arm's dev recovery is `45.81%`, so it can fail the held-out recall gate even though `K_byte = 32` won the byte-BPB comparison. The gradient arm clears recovery and byte safety on these three seeds. With `n = 3` those paired intervals are not the held-out test.

## 5. Held-Out Plan

One uninterrupted command, after the freeze commit, under `nice -n 10`, with `--workers` in `{1, 2}`. Repeated `--workers` flags are accepted only when every copy is equal. `--workers=N` is the same flag.

`python scripts/w31_d41_run.py --mode held-out --workers 2 --lock runs/held_out_w31_d41_partial_vocab_high_power.lock --output runs/held_out_w31_d41_partial_vocab_high_power.json`

- Arms (`4`): `untied`, `tied_plain`, `tied_partial_vocab`, `tied_partial_vocab_grad_decoupled`, at the frozen hyperparameters.
- Panels (`4`): `byte:tmt0`, `byte:tmt0x3+swa`, `bpe1025:tmt0`, `bpe1025:tmt0x3+swa`.
- Seeds (`8`): `(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)`. `8 × 4 × 4 = 128` runs. `opt_step = 320`. `df = 7`.
- The output path must not already exist. The JSON file is created with `os.O_CREAT | os.O_EXCL`. The lock is a separate single-attempt `O_EXCL` file. Held-out refuses an arm filter and refuses a non-default hyperparameter object.

### Confirmatory family (`m = 4`, Holm, `alpha = 0.05`)

1. `bpe1025:tmt0x3+swa` live recall: `tied_partial_vocab_grad_decoupled - tied_plain`. Gate: mean `> 0`, `p_holm < 0.05`, and recovery `>= 50%`.
2. `bpe1025:tmt0x3+swa` live recall: `tied_partial_vocab - tied_plain`. Same recall gate.
3. `byte:tmt0x3+swa` prose BPB: `tied_partial_vocab_grad_decoupled - tied_plain`. Gate: mean `<= 0`.
4. `byte:tmt0` prose BPB: `tied_partial_vocab_grad_decoupled - tied_plain`. Gate: mean `<= 0`.

Every other contrast (other panels, `tmt0` recall, associative and two-hop choice, throughput, train peak, B32 peak, peak RSS, param+opt MB, and the partial-vocab byte BPB contrasts) is exploratory. Exploratory rows report the unadjusted paired t and the 95% Paired CI. They are not given a `p_holm` and they are not inside the `m = 4` family.

## 6. Held-Out Seed Freshness

`(28801, 28812, 28823, 28834, 28845, 28856, 28867, 28878)` is disjoint from the dev seeds and from the Wave 27 `(26601…)`, Wave 29 `(27601…)`, and Wave 30 `(28301…)` held-out cohorts. Dev work must not cite these seeds as training results.

## 7. Freeze Digests

LF-normalized SHA-256 of the Wave 31 source in the freeze tree (CRLF is a failure). The plan digest is `plan_sha256()` over the canonical JSON of seeds, frozen hyperparameters, the `m = 4` contrasts, the formulas, and the selection rule.

| Path | SHA-256 |
| --- | --- |
| `src/tmt/runtime/w31_d41_partial_vocab_high_power.py` | `183a1cf743b5b8493822eac57a78c3f46dea2fa82677fdef9bb660ca81266a4c` |
| `scripts/w31_d41_run.py` | `c403c912e8c0ffd8a8fe49d8a743dcc7391d347dd759e68e9be5d5d24b84a85a` |
| `scripts/w31_d41_report.py` | `41c3a3dac3906e8f402ba06853989f195ee7528db1334f38df6ed2095647237c` |
| `test/model/test_w31_d41_partial_vocab_high_power.py` | `37f6d65ae7763be277a6657d1a9ee4ebb364c2c6f93341a0b49651ea30c4c6de` |
