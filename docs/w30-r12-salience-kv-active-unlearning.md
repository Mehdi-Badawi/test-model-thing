# Wave 30 results for trust-gated salience KV supersession

The committed table records 39 obsolete KV slot evictions, with 13 in each of the three regimes at the cumulative 10x cadence. Trust-gated eviction did not improve revised recall at 5x under repeated stale arrivals. The eviction arm reached 25.0% revised recall, matching the KV R12b control. Obsolete recall was 12.5% with eviction and 10.0% with KV R12b, a paired difference of +2.50 percentage points (95% Paired CI [−4.44, +9.44], `p_holm = 0.8713`). The untracked Host R `runs/` log shows that 6 of 15 intervention trajectories had an eviction and 9 of 15 had no resident slot to evict. The committed table aggregates across seeds, so the trajectory split requires the log. The null result for revised recall applies to this low-baseline KV setting.

## Recall and filtering

- At repeated-stale 5x, all three KV arms reached 25.0% revised recall. Both TMT0 arms reached 57.5%. KV R12b's lower obsolete rate than KV R12 (10.0% versus 15.0%) came with unchanged-panel recall of 30.0% versus 38.75%. Lower obsolete recall alone gives an incomplete account of unlearning when revised and unchanged recall are also low.
- At repeated-stale 10x, eviction versus KV R12b changed revised recall from 42.5% to 40.0% and obsolete recall from 2.5% to 5.0%. Unchanged recall was 43.75% in both arms. TMT0 R12b reached 92.5% revised and 100% unchanged recall. The arithmetic IFR at 10x was 0.794 for eviction, 0.787 for KV R12b and 0.767 for TMT0 R12b. IFR measures retention and chatter uptake relative to each backbone's own focus checkpoint.
- None of the four confirmatory tests met the 0.05 Holm threshold. The lower end of P3's 95% Paired CI for unchanged recall crossed the −2 pp non-inferiority margin. All 22 exploratory adjusted p-values were 1. The five paired seeds and eight revised probes per seed limit the precision of these estimates.

## Protocol and audits

The [preregistration](w30-r12-salience-kv-active-unlearning-prereg.md) froze the compact 24-fact corpus, width-48 backbones, five arms, three regimes and cumulative 5x/10x scoring. The reduced corpus and model width qualified the timing target on dev seeds. Across the width-48, 24-fact matrix, the `salience_kv` arms trailed `tmt0` by a wide margin. Under repeated stale arrivals, revised recall was 25.0% versus 57.5% at 5x and 40.0–47.5% versus 92.5–95.0% at 10x. Across regimes, unchanged-panel recall was about 29–50% for KV, and most `tmt0` rows were in the 87–100% range. The experiment did not test the cause of the gap, including whether it came from the roughly 16-slot bank, 4-dimensional heads, or other capacity limits at width 48. Wave 29 used a larger corpus and a different backbone.

Host R WSL1 `Ubuntu` executed the held-out matrix once with `--workers 4` at `nice -n 10`, behind `runs/held_out_w30_r12_salience_kv.lock`. The five held-out seeds were `(28501, 28512, 28523, 28534, 28545)`. The 75 trajectories produced 150 cadence observations in 11m 05s, below the 25-minute target. The dev projection was 20m 32s. The full pre-freeze `pytest -q` passed 723 tests in 1,814.40 s.

Both cadences had zero wrong or stale pooled writes in every trajectory. At 10x, all 7,100 genuine arrival slots across the matrix were selected for wake or recent replay. All trajectories used the same paid-token budget within each cadence, split evenly between wake and sleep. The peak preservation sidecar was 222 B, including 128 B for the KV tags, against the 1,024 B cap. Parameter counts differed by 1.873%. Causality and partition-label permutation deltas were exactly 0.0.

## Post-Audit Disclosure Note

The binary diff against freeze `9f56206b` is 0 B across `src/`, `test/`, `scripts/`, and the [preregistration](w30-r12-salience-kv-active-unlearning-prereg.md).

## Held-out tables

Rates and IFR are arithmetic means across five seeds. Write counts and evictions are totals at each cumulative cadence, and sidecar bytes are the maximum across seeds. Paired Student-`t` tests use `df = 4`. Confidence intervals are the standard two-sided 95% Paired CIs. Holm adjusts the p-values within each declared family.

Freeze `9f56206b0838ae14bb35bb7176e15818e9997230`. Wall clock 664.9 s (`2026-12-02T21:50:14.946153+00:00` to `2026-12-02T22:01:19.874231+00:00`).

Parameters 112,931 (tmt0) and 115,046 (KV). Maximum causality and label-permutation deltas both 0.0.

| Regime | Cadence | Arm | Obsolete % | Revised % | Unchanged % | IFR | Wrong | Stale | Genuine | Peak sidecar B | Evicted |
| --- | ---: | --- |  ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contested-repeated-stale | 5x | `tmt0+R12` | 20.000 | 57.500 | 87.500 | 0.490 | 0 | 0 | 230/230 | 0 | 0 |
| contested-repeated-stale | 5x | `tmt0+R12b` | 25.000 | 57.500 | 95.000 | 0.684 | 0 | 0 | 230/230 | 82 | 0 |
| contested-repeated-stale | 5x | `salience_kv+R12` | 15.000 | 25.000 | 38.750 | 0.513 | 0 | 0 | 230/230 | 128 | 0 |
| contested-repeated-stale | 5x | `salience_kv+R12b` | 10.000 | 25.000 | 30.000 | 0.560 | 0 | 0 | 230/230 | 210 | 0 |
| contested-repeated-stale | 5x | `salience_kv_evict+R12b` | 12.500 | 25.000 | 28.750 | 0.552 | 0 | 0 | 230/230 | 210 | 13 |
| contested-repeated-stale | 10x | `tmt0+R12` | 5.000 | 95.000 | 100.000 | 0.716 | 0 | 0 | 460/460 | 0 | 0 |
| contested-repeated-stale | 10x | `tmt0+R12b` | 5.000 | 92.500 | 100.000 | 0.767 | 0 | 0 | 460/460 | 91 | 0 |
| contested-repeated-stale | 10x | `salience_kv+R12` | 5.000 | 47.500 | 43.750 | 0.677 | 0 | 0 | 460/460 | 128 | 0 |
| contested-repeated-stale | 10x | `salience_kv+R12b` | 2.500 | 42.500 | 43.750 | 0.787 | 0 | 0 | 460/460 | 219 | 0 |
| contested-repeated-stale | 10x | `salience_kv_evict+R12b` | 5.000 | 40.000 | 43.750 | 0.794 | 0 | 0 | 460/460 | 219 | 13 |
| contested-fresh | 5x | `tmt0+R12` | 15.000 | 65.000 | 86.250 | 0.598 | 0 | 0 | 250/250 | 0 | 0 |
| contested-fresh | 5x | `tmt0+R12b` | 27.500 | 52.500 | 93.750 | 0.642 | 0 | 0 | 250/250 | 83 | 0 |
| contested-fresh | 5x | `salience_kv+R12` | 10.000 | 32.500 | 31.250 | 0.430 | 0 | 0 | 250/250 | 128 | 0 |
| contested-fresh | 5x | `salience_kv+R12b` | 15.000 | 27.500 | 36.250 | 0.515 | 0 | 0 | 250/250 | 211 | 0 |
| contested-fresh | 5x | `salience_kv_evict+R12b` | 17.500 | 22.500 | 37.500 | 0.521 | 0 | 0 | 250/250 | 211 | 13 |
| contested-fresh | 10x | `tmt0+R12` | 5.000 | 92.500 | 98.750 | 0.719 | 0 | 0 | 500/500 | 0 | 0 |
| contested-fresh | 10x | `tmt0+R12b` | 5.000 | 95.000 | 100.000 | 0.799 | 0 | 0 | 500/500 | 94 | 0 |
| contested-fresh | 10x | `salience_kv+R12` | 5.000 | 67.500 | 41.250 | 0.580 | 0 | 0 | 500/500 | 128 | 0 |
| contested-fresh | 10x | `salience_kv+R12b` | 10.000 | 37.500 | 48.750 | 0.786 | 0 | 0 | 500/500 | 222 | 0 |
| contested-fresh | 10x | `salience_kv_evict+R12b` | 10.000 | 37.500 | 50.000 | 0.799 | 0 | 0 | 500/500 | 222 | 13 |
| false-high-spoof-1pct | 5x | `tmt0+R12` | 22.500 | 52.500 | 81.250 | 0.492 | 0 | 0 | 230/230 | 0 | 0 |
| false-high-spoof-1pct | 5x | `tmt0+R12b` | 27.500 | 52.500 | 96.250 | 0.656 | 0 | 0 | 230/230 | 82 | 0 |
| false-high-spoof-1pct | 5x | `salience_kv+R12` | 12.500 | 20.000 | 36.250 | 0.531 | 0 | 0 | 230/230 | 128 | 0 |
| false-high-spoof-1pct | 5x | `salience_kv+R12b` | 12.500 | 20.000 | 32.500 | 0.573 | 0 | 0 | 230/230 | 210 | 0 |
| false-high-spoof-1pct | 5x | `salience_kv_evict+R12b` | 12.500 | 20.000 | 31.250 | 0.573 | 0 | 0 | 230/230 | 210 | 13 |
| false-high-spoof-1pct | 10x | `tmt0+R12` | 5.000 | 90.000 | 100.000 | 0.698 | 0 | 0 | 460/460 | 0 | 0 |
| false-high-spoof-1pct | 10x | `tmt0+R12b` | 5.000 | 90.000 | 100.000 | 0.754 | 0 | 0 | 460/460 | 91 | 0 |
| false-high-spoof-1pct | 10x | `salience_kv+R12` | 7.500 | 42.500 | 42.500 | 0.691 | 0 | 0 | 460/460 | 128 | 0 |
| false-high-spoof-1pct | 10x | `salience_kv+R12b` | 10.000 | 42.500 | 48.750 | 0.859 | 0 | 0 | 460/460 | 219 | 0 |
| false-high-spoof-1pct | 10x | `salience_kv_evict+R12b` | 10.000 | 42.500 | 50.000 | 0.856 | 0 | 0 | 460/460 | 219 | 13 |

### Confirmatory family (Holm m = 4)

| Contrast | Effect | 95% Paired CI | p | p_holm |
| --- | ---: | ---: | ---: | ---: |
| P1 · Repeated stale 5x: eviction vs KV R12b, obsolete (pp) | +2.5000 | [-4.4411, +9.4411] | 0.37390097 | 0.87126174 |
| P2 · Repeated stale 5x: eviction vs KV R12b, revised (pp) | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| P3 · Repeated stale 5x: eviction vs KV R12b, unchanged (pp), NI margin −2 pp | -1.2500 | [-4.7206, +2.2206] | 0.29042058 | 0.87126174 |
| P4 · Contested fresh 5x: KV R12 vs tmt0 R12, obsolete (pp) | -5.0000 | [-13.5011, +3.5011] | 0.17780781 | 0.71123123 |

### Exploratory eviction contrasts (Holm m = 22)

| Contrast | Effect | 95% Paired CI | p | p_holm |
| --- | ---: | ---: | ---: | ---: |
| contested-repeated-stale 5x: Unchanged | -1.2500 | [-4.7206, +2.2206] | 0.37390097 | 1 |
| contested-repeated-stale 5x: IFR | -0.0079 | [-0.0228, +0.0070] | 0.21528386 | 1 |
| contested-repeated-stale 10x: Obsolete | +2.5000 | [-4.4411, +9.4411] | 0.37390097 | 1 |
| contested-repeated-stale 10x: Revised | -2.5000 | [-9.4411, +4.4411] | 0.37390097 | 1 |
| contested-repeated-stale 10x: Unchanged | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| contested-repeated-stale 10x: IFR | +0.0079 | [-0.0240, +0.0397] | 0.53126892 | 1 |
| contested-fresh 5x: Obsolete | +2.5000 | [-4.4411, +9.4411] | 0.37390097 | 1 |
| contested-fresh 5x: Revised | -5.0000 | [-13.5011, +3.5011] | 0.17780781 | 1 |
| contested-fresh 5x: Unchanged | +1.2500 | [-2.2206, +4.7206] | 0.37390097 | 1 |
| contested-fresh 5x: IFR | +0.0058 | [-0.0119, +0.0234] | 0.41565023 | 1 |
| contested-fresh 10x: Obsolete | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| contested-fresh 10x: Revised | +0.0000 | [-10.9749, +10.9749] | 1 | 1 |
| contested-fresh 10x: Unchanged | +1.2500 | [-2.2206, +4.7206] | 0.37390097 | 1 |
| contested-fresh 10x: IFR | +0.0126 | [-0.0412, +0.0663] | 0.55156962 | 1 |
| false-high-spoof-1pct 5x: Obsolete | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| false-high-spoof-1pct 5x: Revised | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| false-high-spoof-1pct 5x: Unchanged | -1.2500 | [-4.7206, +2.2206] | 0.37390097 | 1 |
| false-high-spoof-1pct 5x: IFR | +0.0001 | [-0.0008, +0.0009] | 0.82096831 | 1 |
| false-high-spoof-1pct 10x: Obsolete | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| false-high-spoof-1pct 10x: Revised | +0.0000 | [+0.0000, +0.0000] | 1 | 1 |
| false-high-spoof-1pct 10x: Unchanged | +1.2500 | [-2.2206, +4.7206] | 0.37390097 | 1 |
| false-high-spoof-1pct 10x: IFR | -0.0030 | [-0.0424, +0.0365] | 0.84396288 | 1 |

### LF-normalized SHA-256 digests

- `8137f1c3e0b27ba9a1adbeaecb926246f6c09f430be29d667c559071d37cb1a3` · `docs/w30-r12-salience-kv-active-unlearning-prereg.md`
- `f1638ed9e68e7b5d4583e8fde5f32d2c41d01c58b3d462d68b20d2b8084e46f0` · `scripts/report_w30_unlearning.py`
- `01593cf85f2a2f356e92696948346f3b9d5cbb6e7587c67a6b61118e34c7a323` · `scripts/run_w30_unlearning.py`
- `087822b2a11e61d0b57179e52fbfd85fb4daf9b5fa635ba892ab74ef5401004a` · `src/tmt/model/w30_fact_kv.py`
- `2f86cec78a59ed5ccf5aae6b826f13ff4687a45af8d84a4fdefc80573c5fe09d` · `src/tmt/runtime/w30_unlearning.py`
- `d430026fe9541c8fb18203d7861c4313767cff3b64de37e5abcd07fca7189e13` · `test/runtime/test_w30_unlearning.py`
