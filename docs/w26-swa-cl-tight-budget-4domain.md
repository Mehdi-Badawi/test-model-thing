# Wave 26B: Four-Domain Eviction Pressure on `tmt0x3+swa`

## Executive Summary

Wave 26 (`c93d5892`) fit 16 Domain-A facts inside a `25,000 B` replay ledger with no pressure to drop them, and uniform `ce_replay_25kb` reached `98.75%` retention. Wave 26B keeps that model and that ledger, and scales the shift to **four sequential domains** (`D1 -> D2 -> D3 -> D4`, `16` facts each, `64` total) under three hard caps (`4,000 B`, `10,000 B`, `25,000 B`).

A fact record is `23 B` (`8 + 13 + 2`). All `64` facts together are `1,472 B`, so a fact-only buffer would still fit in `4,000 B`. The ledger that is actually capped is the Wave 26 mixed stream (associative recall, 2-hop recall, prose, and facts). That stream does not fit. After `D4`, uniform replay keeps **`23.0 / 64`** unique facts at `4,000 B`, **`37.0 / 64`** at `10,000 B`, and **`59.8 / 64`** at `25,000 B`, while every seed's serialized total stays at or under its cap (max `3,998 B`, `9,999 B`, `24,995 B`).

**Held-out** (`n = 5`, seeds `(26301, 26312, 26323, 26334, 26345)`, `df = 4`, `wall = 804.4 s`, `workers = 5`, Host R WSL1 CPU). Paired Student-`t` with Holm-Bonferroni correction inside three pre-registered families per metric: `versus_zero` (`m = 10`), `within_cap` (`m = 12`), `architecture` (`m = 1`).

1. **Uniform replay is the retention method.** `tmt0x3+swa::uniform_ce_replay_25kb` holds **`95.42 ± 3.09%`** mean prior retention `mean(D1, D2, D3)` after `D4`, against **`24.58 ± 4.75%`** for `online_zero_replay` (**`+70.83 pp`**, Holm CI `[+59.34, +82.33]`, `p_holm = 0.000046`, `5/5`). The same arm at `4,000 B` is already **`74.58 ± 2.72%`** (**`+50.00 pp`**, Holm CI `[+38.93, +61.07]`, `p_holm = 0.00015`, `5/5`). Held-out `D4` acquisition is `100%` for zero replay and for every uniform and KL `swa` arm, and it is also `100%` on `swa::salience_micro_replay_10kb` and `swa::salience_micro_replay_25kb`. It is `98.75 ± 2.80%` on `swa::salience_micro_replay_4kb` and `95.00 ± 11.18%` on `tmt0::salience_kl_anchor_10kb`.
2. **Salience and the KL anchor spend the cap worse than uniform on old facts.** At `25,000 B`, salience micro-replay is **`-12.08 pp`** vs uniform (Holm CI `[-19.06, -5.10]`, `p_holm = 0.0067`, `0/5`) and `salience_kl_anchor_25kb` is **`-14.58 pp`** vs `uniform_ce_replay_25kb` (Holm CI `[-22.83, -6.34]`, `p_holm = 0.0067`, `0/5`). That `-14.58 pp` difference is the combined cost of salience-weighted eviction (`-12.08 pp` already present in `salience_micro_replay_25kb`, `83.33%` vs `95.42%`) plus the remaining `-2.50 pp` from reserving `5,814 B` for the `T0` KL anchor (`80.83%` vs `83.33%`), rather than the anchor bytes alone. They keep fewer unique facts (`48.8` and `44.8` vs `59.8`).
3. **The anchor's prose gain is real against zero replay and not resolved against uniform.** `salience_kl_anchor_25kb` Phase-4 prose BPB is **`2.344 ± 0.237`** versus **`5.841 ± 0.480`** for zero replay (**`-3.496`**, `p_holm = 0.0010`, `0/5` wins on BPB). Versus uniform at the same cap the point estimate is **`-0.159`** and the within-cap Holm test does not clear (`p_holm = 0.66`).
4. **`tmt0x3+swa` does not beat `tmt0` on fact retention under a matched `10 KB` anchor.** Prior-retention difference **`+1.25 pp`**, Holm CI `[-3.79, +6.29]`, `p_holm = 0.53`. It does beat `tmt0` on Phase-4 live recall: **`95.94%` vs `38.91%`**, **`+57.03 pp`**, Holm CI `[+49.58, +64.48]`, `p_holm = 0.000029`, `5/5`.

Parameter counts stay inside the Wave 26 match: spread **`0.91%`**.

---

## Protocol

- **Architectures.** `tmt0` (`dim = 56`) and `tmt0x3+swa` (`dim = 48`, `swa_window = 48`, `swa_heads = 4`, `swa_head_dim = 8`). One shared `D1` training run per architecture, then each arm continues from that snapshot.
- **Updates.** `D1 = 260`, `D2 = D3 = D4 = 60` (`440` optimizer steps on every arm). `D1` is associative recall, 2-hop recall, train prose, and `fa` facts. Each later domain is new facts plus shifted prose, with no earlier-domain tokens in the primary stream. `format_control` spends `D2..D4` on a fresh `D1`-distribution stream and stores `0 B`.
- **Ledger.** Replay records use the Wave 26 encoder, not the off-by-one doc formula:

  `len(rec) = 8 + len(seq) + 2 * n_ans`

  The `8 B` header is `<HHf` (`uint16` length, `uint16` answer count, `float32` context weight). `seq` is the input tokens plus the final target byte. Anchor documents store top-`8` token ids as `uint16` and log-probs as `float32`:

  `len(blob) = 4 + len(seq) + n_pos * topk * 6`

  Float32 header weights, anchor log-probs, and int4 scale/min metadata round-trip in the unit tests. After every merge, `bytes_replay + bytes_anchor <= cap`.
- **Eviction.** The retained ledger plus the new phase's examples are repacked. Evicted records are dropped and cannot return. Uniform shuffles. Salience is Efraimidis-Spirakis with surprise weights clamped to `[0.5, 2.0]`. The KL anchor is most-recent `D1` prose first. Its soft budget is `floor(cap * 0.25)`; the first document is kept whenever it fits in the full cap, which is why `4 KB` and `10 KB` each store one `1,964 B` anchor and give the rest to replay.
- **What is measured after `D4`.** `mean(D1, D2, D3)` choice retention, each domain, `D4` acquisition, Phase-4 live recall (mean of 1-hop and 2-hop), Phase-4 prose BPB, exact bytes, unique facts still in the ledger, and train tokens/s.

### Dev calibration (`(11, 22, 33)` only)

Selection rule, fixed before held-out: maximize `tmt0x3+swa::salience_kl_anchor_10kb` mean prior retention among points with `D4` acquisition `>= 90%`. Ties break toward lower Phase-4 prose BPB, then higher `uniform_ce_replay_4kb` prior retention. `replay_weight` stayed at the Wave 26 value `1.0` and was not swept. The grid used a reduced arm list, so its replay RNG stream is not the frozen full-suite stream. The table below is that grid. The dev table further down is the full 12-arm suite at the frozen point.

| Point | `p2, p3, p4` LR scale | KL weight | Anchor fraction | KL `10 KB` prior | KL `10 KB` `D4` | KL `10 KB` BPB | Uniform `4 KB` prior |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `0.8, 0.8, 0.8` | `0.50` | `0.50` | `79.17%` | `100%` | `2.378` | `79.86%` |
| **B** | **`0.5, 0.5, 0.5`** | **`0.25`** | **`0.25`** | **`81.94%`** | **`97.92%`** | **`2.669`** | **`82.64%`** |
| C | `0.8, 0.6, 0.4` | `0.75` | `0.40` | `76.39%` | `100%` | `2.243` | `83.33%` |
| D | `1.0, 1.0, 0.8` | `0.50` | `0.60` | `75.69%` | `100%` | `2.535` | `80.56%` |

Point B is the only interior winner on the pre-registered metric. Point C has better prose BPB and was not selected, because prior retention ranked first. Later-phase LR scales the schedule base `config['lr'][2]` (the Wave 26 mechanism). The decay breakpoints stay put.

### Dev suite at the frozen point (`wall = 675.4 s`, `workers = 3`)

| Arm | Prior `mean(D1..D3)` | `D1` | `D2` | `D3` | `D4` | P4 recall | P4 BPB | Bytes (mean) | Facts kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa::online_zero_replay` | `38.89 ± 6.36%` | `41.67%` | `20.83%` | `54.17%` | `100%` | `63.80%` | `5.572` | `0` | `0` |
| `swa::format_control` | `50.69 ± 4.34%` | `100%` | `18.75%` | `33.33%` | `39.58%` | `99.74%` | `1.552` | `0` | `0` |
| `swa::uniform_ce_replay_4kb` | `81.94 ± 7.32%` | `56.25%` | `95.83%` | `93.75%` | `100%` | `90.89%` | `3.516` | `3,991` | `23.0` |
| `swa::salience_micro_replay_4kb` | `71.53 ± 6.70%` | `41.67%` | `81.25%` | `91.67%` | `97.92%` | `86.46%` | `3.394` | `3,990` | `24.0` |
| `swa::salience_kl_anchor_4kb` | `71.53 ± 13.87%` | `50.00%` | `72.92%` | `91.67%` | `100%` | `86.72%` | `3.316` | `3,987` | `18.3` |
| `swa::uniform_ce_replay_10kb` | `86.81 ± 10.28%` | `70.83%` | `93.75%` | `95.83%` | `100%` | `94.79%` | `2.887` | `9,985` | `38.3` |
| `swa::salience_micro_replay_10kb` | `81.94 ± 11.47%` | `56.25%` | `91.67%` | `97.92%` | `100%` | `97.92%` | `2.786` | `9,992` | `37.3` |
| `swa::salience_kl_anchor_10kb` | `81.25 ± 13.01%` | `62.50%` | `87.50%` | `93.75%` | `100%` | `98.18%` | `2.669` | `9,993` | `29.7` |
| `swa::uniform_ce_replay_25kb` | `95.14 ± 3.18%` | `91.67%` | `97.92%` | `95.83%` | `97.92%` | `97.92%` | `2.515` | `24,993` | `59.0` |
| `swa::salience_micro_replay_25kb` | `87.50 ± 11.60%` | `75.00%` | `91.67%` | `95.83%` | `100%` | `99.22%` | `2.308` | `24,989` | `48.0` |
| `swa::salience_kl_anchor_25kb` | `86.11 ± 9.62%` | `68.75%` | `93.75%` | `95.83%` | `100%` | `98.70%` | `2.265` | `24,986` | `46.3` |
| `tmt0::salience_kl_anchor_10kb` | `74.31 ± 2.41%` | `50.00%` | `81.25%` | `91.67%` | `95.83%` | `43.23%` | `3.968` | `9,990` | `31.0` |

`swa` means `tmt0x3+swa`. Dev `n = 3`, so those intervals are descriptive. Held-out is the confirmatory test.

---

## Held-Out Results

One execution on freeze `54a276715f9be8bbddef807de0f85593702ba7f5`. Marker `runs/held_out_w26b_cl_54a2767.lock` (`O_EXCL`). Output `runs/held_out_w26b_cl_54a2767.json` (gitignored).

### Mean ± SD (`n = 5`)

| Arm | Prior | `D1` | `D2` | `D3` | `D4` | P4 recall (1-hop / 2-hop) | P4 BPB | Bytes replay + anchor | Facts | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `swa::online_zero_replay` | `24.58 ± 4.75%` | `16.25 ± 9.48%` | `25.00 ± 7.65%` | `32.50 ± 14.92%` | `100%` | `67.66 ± 12.83%` (`74.1 / 61.3`) | `5.841 ± 0.480` | `0` | `0` | `2,626` |
| `swa::format_control` | `49.58 ± 4.01%` | `100%` | `23.75 ± 5.23%` | `25.00 ± 9.88%` | `25.00 ± 7.65%` | `100%` (`100 / 100`) | `1.579 ± 0.410` | `0` | `0` | `2,847` |
| `swa::uniform_ce_replay_4kb` | `74.58 ± 2.72%` | `41.25 ± 5.59%` | `83.75 ± 9.48%` | `98.75 ± 2.80%` | `100%` | `93.28 ± 6.41%` (`95.6 / 90.9`) | `3.471 ± 0.639` | `3,993 + 0` | `23.0` | `2,001` |
| `swa::salience_micro_replay_4kb` | `70.00 ± 4.32%` | `37.50 ± 8.84%` | `75.00 ± 7.65%` | `97.50 ± 3.42%` | `98.75 ± 2.80%` | `95.31 ± 1.99%` (`95.6 / 95.0`) | `3.358 ± 0.285` | `3,985 + 0` | `23.8` | `1,748` |
| `swa::salience_kl_anchor_4kb` | `62.92 ± 7.42%` | `30.00 ± 11.18%` | `66.25 ± 11.35%` | `92.50 ± 8.15%` | `100%` | `90.94 ± 6.22%` (`92.2 / 89.7`) | `3.319 ± 0.499` | `2,022 + 1,964` | `16.4` | `1,874` |
| `swa::uniform_ce_replay_10kb` | `81.25 ± 3.90%` | `56.25 ± 7.65%` | `91.25 ± 3.42%` | `96.25 ± 5.59%` | `100%` | `97.34 ± 1.71%` (`98.8 / 95.9`) | `2.996 ± 0.206` | `9,992 + 0` | `37.0` | `1,774` |
| `swa::salience_micro_replay_10kb` | `77.50 ± 3.09%` | `42.50 ± 9.27%` | `90.00 ± 7.13%` | `100%` | `100%` | `97.34 ± 2.11%` (`97.5 / 97.2`) | `2.889 ± 0.215` | `9,989 + 0` | `36.6` | `1,740` |
| `swa::salience_kl_anchor_10kb` | `74.17 ± 3.16%` | `40.00 ± 7.13%` | `86.25 ± 5.23%` | `96.25 ± 5.59%` | `100%` | `95.94 ± 1.02%` (`94.7 / 97.2`) | `2.687 ± 0.250` | `8,025 + 1,964` | `32.4` | `1,492` |
| `swa::uniform_ce_replay_25kb` | **`95.42 ± 3.09%`** | **`88.75 ± 6.85%`** | `97.50 ± 5.59%` | `100%` | `100%` | `97.19 ± 0.89%` (`98.8 / 95.6`) | `2.503 ± 0.313` | `24,992 + 0` | **`59.8`** | `1,789` |
| `swa::salience_micro_replay_25kb` | `83.33 ± 4.66%` | `58.75 ± 7.13%` | `91.25 ± 8.39%` | `100%` | `100%` | **`98.91 ± 0.70%`** (`99.1 / 98.8`) | `2.436 ± 0.316` | `24,989 + 0` | `48.8` | `1,961` |
| `swa::salience_kl_anchor_25kb` | `80.83 ± 5.59%` | `50.00 ± 11.69%` | `95.00 ± 5.23%` | `97.50 ± 5.59%` | `100%` | `98.91 ± 1.05%` (`99.1 / 98.8`) | **`2.344 ± 0.237`** | `19,178 + 5,814` | `44.8` | `1,843` |
| `tmt0::salience_kl_anchor_10kb` | `72.92 ± 4.42%` | `42.50 ± 8.15%` | `81.25 ± 7.65%` | `95.00 ± 5.23%` | `95.00 ± 11.18%` | `38.91 ± 5.13%` (`42.2 / 35.6`) | `3.217 ± 0.482` | `8,024 + 1,964` | `31.6` | `1,904` |

Every budgeted seed satisfies `bytes_total <= cap`. Record-eviction counts are about `5,160` (`4 KB`), `4,990` (`10 KB`), and `4,570` (`25 KB`) on the uniform arms. Peak RSS is about `94 MB`.

### Holm contrasts that decide the claims (`df = 4`)

| Metric | Family (`m`) | Comparison | Mean diff | Holm CI | `p_holm` | Sig | W/L/T |
| --- | --- | --- | ---: | --- | ---: | :---: | :---: |
| Prior | versus zero (10) | uniform `4 KB` − zero | `+50.00 pp` | `[+38.93, +61.07]` | `0.00015` | Yes | `5/0/0` |
| Prior | versus zero (10) | uniform `10 KB` − zero | `+56.67 pp` | `[+48.10, +65.24]` | `0.000032` | Yes | `5/0/0` |
| Prior | versus zero (10) | uniform `25 KB` − zero | `+70.83 pp` | `[+59.34, +82.33]` | `0.000046` | Yes | `5/0/0` |
| Prior | versus zero (10) | salience `25 KB` − zero | `+58.75 pp` | `[+49.01, +68.49]` | `0.000046` | Yes | `5/0/0` |
| Prior | versus zero (10) | KL `25 KB` − zero | `+56.25 pp` | `[+43.74, +68.76]` | `0.00016` | Yes | `5/0/0` |
| Prior | within cap (12) | salience `25 KB` − uniform `25 KB` | `−12.08 pp` | `[−19.06, −5.10]` | `0.0067` | Yes | `0/5/0` |
| Prior | within cap (12) | KL `25 KB` − uniform `25 KB` | `−14.58 pp` | `[−22.83, −6.34]` | `0.0067` | Yes | `0/5/0` |
| Prior | within cap (12) | uniform `25 KB` − uniform `4 KB` | `+20.83 pp` | `[+8.57, +33.09]` | `0.0067` | Yes | `5/0/0` |
| Prior | within cap (12) | uniform `25 KB` − uniform `10 KB` | `+14.17 pp` | `[+1.55, +26.78]` | `0.033` | Yes | `5/0/0` |
| Prior | within cap (12) | uniform `10 KB` − uniform `4 KB` | `+6.67 pp` | `[−4.12, +17.46]` | `0.24` | No | `4/1/0` |
| Prior | architecture (1) | `swa` KL `10 KB` − `tmt0` KL `10 KB` | `+1.25 pp` | `[−3.79, +6.29]` | `0.53` | No | `2/1/2` |
| `D1` | versus zero (10) | uniform `4 KB` − zero | `+25.00 pp` | `[+14.25, +35.75]` | `0.0020` | Yes | `5/0/0` |
| `D1` | versus zero (10) | uniform `25 KB` − zero | `+72.50 pp` | `[+42.01, +103.0]` | `0.0020` | Yes | `5/0/0` |
| `D1` | within cap (12) | uniform `25 KB` − uniform `4 KB` | `+47.50 pp` | `[+21.32, +73.68]` | `0.0053` | Yes | `5/0/0` |
| `D4` | versus zero (10) | uniform `4 KB` or `25 KB` − zero | `0` | `[0, 0]` | `1` | No | `0/0/5` |
| `D4` | versus zero (10) | format control − zero | `−75.00 pp` | `[−94.16, −55.84]` | `0.00026` | Yes | `0/5/0` |
| Recall | architecture (1) | `swa` KL `10 KB` − `tmt0` KL `10 KB` | `+57.03 pp` | `[+49.58, +64.48]` | `0.000029` | Yes | `5/0/0` |
| BPB | versus zero (10) | KL `25 KB` − zero | `−3.496` | `[−4.756, −2.237]` | `0.0010` | Yes | `0/5/0` |
| BPB | within cap (12) | KL `25 KB` − uniform `25 KB` | `−0.159` | `[−0.521, +0.204]` | `0.66` | No | `1/4/0` |

The other nine versus-zero prior tests (every budgeted arm, plus format control) are also Holm-significant at `m = 10`. Format control's prior win is `D1 = 100%` with `D2` and `D3` near chance. It is not evidence that a `0 B` policy retains later domains. The `−14.58 pp` prior contrast (`salience_kl_anchor_25kb` versus `uniform_ce_replay_25kb`) is the combined cost of salience-weighted eviction (`−12.08 pp` already present in `salience_micro_replay_25kb`, `83.33%` vs `95.42%`) plus the remaining `−2.50 pp` from reserving `5,814 B` for the `T0` KL anchor (`80.83%` vs `83.33%`). It is not the cost of the anchor bytes alone.

Phase-4 live recall versus zero is large in the point estimates (`+23` to `+31 pp`) and mostly not Holm-significant in the `m = 10` family, because zero-replay recall varies by `±12.8 pp`. The `25 KB` KL arm (`p_holm = 0.050`) and format control (`p_holm = 0.049`) are the two that clear it.

---

## Honest Trade-Offs

1. **Cap buys old-domain coverage, and `D1` is where it shows.** `D3` is already `98.75%` at `4 KB` uniform. `D1` moves from `41.25%` at `4 KB` to `88.75%` at `25 KB`. The `4 KB` to `10 KB` prior step (`+6.67 pp`) is not Holm-significant; `10 KB` to `25 KB` (`+14.17 pp`) is.
2. **Surprise weighting is the wrong eviction rule for this fact mixture.** High-loss copies crowd out a broader set of facts. Uniform, which is a random subset of the retained ledger plus the new phase, keeps more distinct `fact:` ids and more prior accuracy.
3. **Reserving bytes for a prose anchor costs facts.** At `4 KB` the anchor is half the budget (`1,964 / 3,986 B`) and unique facts fall to `16.4`. The BPB improvement against uniform is in the right direction at every cap and is not significant after the within-cap correction.
4. **Current-domain learning does not need replay.** Held-out `D4` is `100%` with an empty buffer (`online_zero_replay`) and with uniform replay, versus `98.75 ± 2.80%` on `swa::salience_micro_replay_4kb` and `95.00 ± 11.18%` on `tmt0::salience_kl_anchor_10kb`. Replay is a retention tool.
5. **Hybrid SWA's held-out advantage on this protocol is live recall, not the fact ledger.** The `10 KB` KL prior comparison against `tmt0` is a null. The recall comparison is not.
6. **Scale.** About `42k` parameters, synthetic four-answer facts, and compact prose. A fact-only store of the `64` strings would not have produced this eviction curve.

---

## Reproduce

Dev and the calibration grid may be re-run. Held-out may not: the `O_EXCL` marker already exists.

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src \
  /root/tmt-venv-cpu/bin/python scripts/run_w26b_tight_budget_cl.py \
  --mode dev --workers 3 --output runs/w26b_dev_selected.json
```

Held-out command that was executed once:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src \
  /root/tmt-venv-cpu/bin/python scripts/run_w26b_tight_budget_cl.py \
  --mode held_out --workers 5 \
  --output runs/held_out_w26b_cl_54a2767.json \
  --marker runs/held_out_w26b_cl_54a2767.lock
```

Pytest, from the repo root:

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

---

## Freeze And LF SHA-256 Digests

- **Freeze commit:** `54a276715f9be8bbddef807de0f85593702ba7f5`
- **Post-freeze `src/` and `test/` diff:** `git diff --binary 54a276715f9be8bbddef807de0f85593702ba7f5..HEAD -- src/ test/` is `0` bytes.
- Digests are `git -c core.autocrlf=false show 54a276715f9be8bbddef807de0f85593702ba7f5:<path> | sha256sum` (LF git blobs, `0` CR bytes).

| File / artifact | LF SHA-256 |
| --- | --- |
| `src/tmt/runtime/w26b_tight_budget_cl.py` | `ca206fc5e12911f3304538f07f5cad54d089bdbdab8f53cba41d6ca50401ba8d` |
| `test/runtime/test_w26b_tight_budget_cl.py` | `766b108c5d4c8a14cf0d86fb24bc1654445e6fd78185d7803a8e2a1642a77079` |
| `scripts/run_w26b_tight_budget_cl.py` | `ff066399104d0e35066b141063eb24214fb260fe5b25c317930c607f3b13c65e` |
| `runs/held_out_w26b_cl_54a2767.json` *(gitignored)* | `3f8af30b10ab36066d20c40c49b88a24b93c01c74ca20fd748061a0560878de8` |
