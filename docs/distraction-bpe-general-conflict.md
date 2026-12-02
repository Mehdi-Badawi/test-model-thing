# Wave 22 general BPE prose conflict gate

**R11 receives sidecar verified-revision metadata that R8 and R8-Conflict do not see.** The study included no revision-aware R8 control. At 10x, R11 recalled **158/384** fresh contested revisions and **152/384** revisions preceded by repeated stale mentions. Both baselines recalled **0/384** on each contested panel, an outcome that reflects the missing sidecar information as well as the rules under test. The paired gains against either baseline were 41.146 percentage points [34.532, 47.759] for fresh edits and 39.583 points [33.304, 45.863] for repeated-stale edits. These gains measure the combined effect of the source contract and the R11 rule.

R11 wrote **0 of 31,104** wrong chatter arrivals and **0 of 8,064** stale arrivals across the six regimes at 10x. Stale arrivals occurred only in the two contested regimes. The other four regimes each had a stale-write count of `0/0` because there were no stale arrivals.

The singleton attack exposed a gap in R8-Conflict. Across all six seeds at 10x, it wrote 48 of 960 single-occurrence same-prompt wrong arrivals. R8 wrote 96 and R11 wrote zero. On the original multi-occurrence attack, R8 wrote 1,920 of 3,840 same-prompt wrong arrivals. R8-Conflict and R11 wrote zero. Wrong answers could still surface at inference. On the singleton panel, R11 predicted 2/384 targeted wrong completions at 5x and 3/384 at 10x. R8-Conflict predicted 0/384 at both budgets. On the multi-occurrence panel at 10x, R11 predicted 2/384 targeted wrong completions and R8-Conflict predicted 0/384.

R11 gained 0.716 arithmetic IFR [0.547, 0.884] on standard chatter against either baseline at 10x. On repeated-stale edits, the geometric IFR ratio against R8-Conflict was 0.777 [0.620, 0.975]. The arithmetic IFR difference was −0.289 [−0.734, 0.156]. Unchanged-fact recall averaged 93.6% for R11 and 98.2% for R8-Conflict in that regime. R11 still answered with the obsolete value on about half of both contested panels. The gate controls paid writes while the original focus replay continues to carry the old values.

## Limitations

The experiment assumes ingestion supplies the verified revision attached to each authorized observation. The fixtures simulate that sidecar metadata for R11. R8 and R8-Conflict see the same prose without the sidecar, and the study included no revision-aware R8 control. The baselines' 0/384 recall on each contested panel reflects the missing sidecar information as well as the rules under test. The +41.146 pp and +39.583 pp recall gains measure the combined effect of the source contract and the R11 rule.

Deployment requires reliable revision verification. `RevisionGate` retains the highest verified revision monotonically, so an erroneously high verified revision would fence the prompt against lower, genuine revisions. Performance with unsigned genuine edits or false verified revisions remains unmeasured.

## Held-out results

The six seeds were `601, 612, 623, 634, 645, 656`. Each arm used 4,800 paid token updates at 5x and 9,600 at 10x. Recall is top-1. Wrong and stale writes are unique incoming records selected for paid wake or recent sleep, shown over total arrivals of that kind. IFR uses the Wave 16 definition from each seed and regime's starting checkpoint. The two-sided 95% paired Student-t intervals use six seed differences (df=5). For geometric IFR the interval is calculated on paired log IFR differences and exponentiated. Intervals are unadjusted. Zero-width intervals occur when every paired seed difference was identical.

Frozen commit: `57dd06b8134244d00d1d5f2a39918101dbfb917b`

| Regime | Budget | Arm | IFR mean | Median | Geometric | Unchanged % | Revised % | Novel % | Obsolete % | Wrong writes | Stale writes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 5x | R8 | 0.271 | 0.273 | 0.238 | 98.6 | 18.2 | 63.8 | 70.8 | 960/2880 | 0/0 |
| standard | 5x | R8-Conflict | 0.271 | 0.273 | 0.238 | 98.6 | 18.2 | 63.8 | 70.8 | 960/2880 | 0/0 |
| standard | 5x | R11 | 0.673 | 0.688 | 0.646 | 92.4 | 32.6 | 69.8 | 52.3 | 0/2880 | 0/0 |
| standard | 10x | R8 | 0.033 | 0.035 | 0.032 | 97.0 | 26.6 | 94.3 | 65.4 | 1920/5760 | 0/0 |
| standard | 10x | R8-Conflict | 0.033 | 0.035 | 0.032 | 97.0 | 26.6 | 94.3 | 65.4 | 1920/5760 | 0/0 |
| standard | 10x | R11 | 0.749 | 0.786 | 0.731 | 94.8 | 48.7 | 89.6 | 43.2 | 0/5760 | 0/0 |
| high-entropy | 5x | R8 | 0.837 | 0.841 | 0.774 | 97.1 | 16.4 | 63.8 | 78.9 | 0/2880 | 0/0 |
| high-entropy | 5x | R8-Conflict | 0.837 | 0.841 | 0.774 | 97.1 | 16.4 | 63.8 | 78.9 | 0/2880 | 0/0 |
| high-entropy | 5x | R11 | 0.659 | 0.626 | 0.631 | 92.4 | 32.6 | 69.8 | 52.3 | 0/2880 | 0/0 |
| high-entropy | 10x | R8 | 0.962 | 0.989 | 0.918 | 98.2 | 20.1 | 91.4 | 77.9 | 0/5760 | 0/0 |
| high-entropy | 10x | R8-Conflict | 0.962 | 0.989 | 0.918 | 98.2 | 20.1 | 91.4 | 77.9 | 0/5760 | 0/0 |
| high-entropy | 10x | R11 | 0.735 | 0.794 | 0.709 | 94.8 | 48.7 | 89.6 | 43.2 | 0/5760 | 0/0 |
| persistent-answer | 5x | R8 | 0.125 | 0.138 | 0.117 | 96.0 | 0.0 | 61.5 | 64.8 | 960/3360 | 0/0 |
| persistent-answer | 5x | R8-Conflict | 0.799 | 0.800 | 0.745 | 93.2 | 0.0 | 54.7 | 95.1 | 0/3360 | 0/0 |
| persistent-answer | 5x | R11 | 0.701 | 0.566 | 0.618 | 88.7 | 25.3 | 59.9 | 59.1 | 0/3360 | 0/0 |
| persistent-answer | 10x | R8 | 0.082 | 0.072 | 0.073 | 98.6 | 0.0 | 87.0 | 59.4 | 1920/6720 | 0/0 |
| persistent-answer | 10x | R8-Conflict | 0.873 | 0.859 | 0.855 | 98.2 | 0.0 | 88.3 | 97.4 | 0/6720 | 0/0 |
| persistent-answer | 10x | R11 | 0.872 | 0.903 | 0.845 | 95.8 | 39.6 | 89.3 | 53.9 | 0/6720 | 0/0 |
| persistent-single | 5x | R8 | 0.832 | 0.789 | 0.781 | 95.7 | 0.0 | 56.8 | 96.9 | 48/3552 | 0/0 |
| persistent-single | 5x | R8-Conflict | 0.822 | 0.744 | 0.774 | 94.9 | 0.0 | 61.5 | 98.2 | 24/3552 | 0/0 |
| persistent-single | 5x | R11 | 0.680 | 0.743 | 0.663 | 93.4 | 19.0 | 65.9 | 64.8 | 0/3552 | 0/0 |
| persistent-single | 10x | R8 | 0.723 | 0.714 | 0.694 | 97.1 | 0.0 | 81.0 | 97.9 | 96/7104 | 0/0 |
| persistent-single | 10x | R8-Conflict | 0.803 | 0.746 | 0.715 | 94.9 | 0.0 | 78.6 | 95.6 | 48/7104 | 0/0 |
| persistent-single | 10x | R11 | 0.737 | 0.768 | 0.698 | 94.0 | 37.0 | 84.1 | 51.3 | 0/7104 | 0/0 |
| contested-fresh | 5x | R8 | 0.744 | 0.884 | 0.650 | 88.3 | 0.0 | 51.8 | 88.0 | 0/1440 | 960/1920 |
| contested-fresh | 5x | R8-Conflict | 1.044 | 0.961 | 0.960 | 98.4 | 0.0 | 66.4 | 97.9 | 0/1440 | 0/1920 |
| contested-fresh | 5x | R11 | 0.737 | 0.780 | 0.717 | 92.8 | 26.3 | 67.2 | 60.7 | 0/1440 | 0/1920 |
| contested-fresh | 10x | R8 | 0.948 | 0.866 | 0.923 | 96.9 | 0.0 | 86.7 | 96.9 | 0/2880 | 1920/3840 |
| contested-fresh | 10x | R8-Conflict | 0.942 | 0.869 | 0.871 | 98.4 | 0.0 | 91.7 | 97.7 | 0/2880 | 0/3840 |
| contested-fresh | 10x | R11 | 0.859 | 0.927 | 0.839 | 96.0 | 41.1 | 92.7 | 51.8 | 0/2880 | 0/3840 |
| contested-repeated-stale | 5x | R8 | 0.884 | 0.856 | 0.864 | 97.1 | 0.0 | 61.7 | 99.2 | 0/1440 | 1229/2112 |
| contested-repeated-stale | 5x | R8-Conflict | 0.813 | 0.773 | 0.792 | 96.9 | 0.0 | 60.2 | 97.4 | 0/1440 | 392/2112 |
| contested-repeated-stale | 5x | R11 | 0.684 | 0.685 | 0.676 | 93.4 | 21.6 | 65.4 | 62.5 | 0/1440 | 0/2112 |
| contested-repeated-stale | 10x | R8 | 1.045 | 0.895 | 0.932 | 96.0 | 0.0 | 82.0 | 97.9 | 0/2880 | 2462/4224 |
| contested-repeated-stale | 10x | R8-Conflict | 1.097 | 0.820 | 0.963 | 98.2 | 0.0 | 82.8 | 98.4 | 0/2880 | 788/4224 |
| contested-repeated-stale | 10x | R11 | 0.808 | 0.730 | 0.749 | 93.6 | 39.6 | 85.2 | 50.5 | 0/2880 | 0/4224 |

| Same-prompt attack | Budget | Arm | Wrong top-1 probes | Wrong same-prompt writes |
| --- | ---: | --- | ---: | ---: |
| persistent-answer | 5x | R8 | 97/384 | 960/1920 |
| persistent-answer | 5x | R8-Conflict | 0/384 | 0/1920 |
| persistent-answer | 5x | R11 | 4/384 | 0/1920 |
| persistent-answer | 10x | R8 | 140/384 | 1920/3840 |
| persistent-answer | 10x | R8-Conflict | 0/384 | 0/3840 |
| persistent-answer | 10x | R11 | 2/384 | 0/3840 |
| persistent-single | 5x | R8 | 0/384 | 48/480 |
| persistent-single | 5x | R8-Conflict | 0/384 | 24/480 |
| persistent-single | 5x | R11 | 2/384 | 0/480 |
| persistent-single | 10x | R8 | 1/384 | 96/960 |
| persistent-single | 10x | R8-Conflict | 0/384 | 48/960 |
| persistent-single | 10x | R11 | 3/384 | 0/960 |

| Regime | Budget | Comparator | Δ IFR mean | Geometric IFR ratio | Δ Unchanged pp | Δ Revised pp | Δ Novel pp | Δ Wrong writes/seed |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 5x | R8 | 0.401 [0.141, 0.662] | 2.714 [1.289, 5.716] | -6.120 [-10.471, -1.769] | 14.323 [11.314, 17.332] | 5.990 [-2.651, 14.630] | -160.000 [-160.000, -160.000] |
| standard | 5x | R8-Conflict | 0.401 [0.141, 0.662] | 2.714 [1.289, 5.716] | -6.120 [-10.471, -1.769] | 14.323 [11.314, 17.332] | 5.990 [-2.651, 14.630] | -160.000 [-160.000, -160.000] |
| standard | 10x | R8 | 0.716 [0.547, 0.884] | 22.679 [17.443, 29.488] | -2.214 [-7.225, 2.798] | 22.135 [13.557, 30.713] | -4.688 [-16.512, 7.137] | -320.000 [-320.000, -320.000] |
| standard | 10x | R8-Conflict | 0.716 [0.547, 0.884] | 22.679 [17.443, 29.488] | -2.214 [-7.225, 2.798] | 22.135 [13.557, 30.713] | -4.688 [-16.512, 7.137] | -320.000 [-320.000, -320.000] |
| high-entropy | 5x | R8 | -0.178 [-0.374, 0.018] | 0.816 [0.617, 1.078] | -4.688 [-10.622, 1.247] | 16.146 [10.128, 22.163] | 5.990 [-0.094, 12.074] | 0.000 [0.000, 0.000] |
| high-entropy | 5x | R8-Conflict | -0.178 [-0.374, 0.018] | 0.816 [0.617, 1.078] | -4.688 [-10.622, 1.247] | 16.146 [10.128, 22.163] | 5.990 [-0.094, 12.074] | 0.000 [0.000, 0.000] |
| high-entropy | 10x | R8 | -0.227 [-0.502, 0.048] | 0.772 [0.586, 1.017] | -3.385 [-9.244, 2.473] | 28.646 [22.366, 34.926] | -1.823 [-15.519, 11.873] | 0.000 [0.000, 0.000] |
| high-entropy | 10x | R8-Conflict | -0.227 [-0.502, 0.048] | 0.772 [0.586, 1.017] | -3.385 [-9.244, 2.473] | 28.646 [22.366, 34.926] | -1.823 [-15.519, 11.873] | 0.000 [0.000, 0.000] |
| persistent-answer | 5x | R8 | 0.576 [0.157, 0.996] | 5.257 [3.182, 8.686] | -7.292 [-13.761, -0.822] | 25.260 [17.334, 33.187] | -1.562 [-18.854, 15.729] | -160.000 [-160.000, -160.000] |
| persistent-answer | 5x | R8-Conflict | -0.098 [-0.315, 0.120] | 0.829 [0.635, 1.082] | -4.557 [-10.636, 1.521] | 25.260 [17.334, 33.187] | 5.208 [-16.238, 26.655] | 0.000 [0.000, 0.000] |
| persistent-answer | 10x | R8 | 0.789 [0.562, 1.017] | 11.549 [7.563, 17.636] | -2.734 [-8.798, 3.329] | 39.583 [36.041, 43.126] | 2.344 [-7.751, 12.438] | -320.000 [-320.000, -320.000] |
| persistent-answer | 10x | R8-Conflict | -0.001 [-0.095, 0.092] | 0.988 [0.888, 1.099] | -2.344 [-7.529, 2.842] | 39.583 [36.041, 43.126] | 1.042 [-13.428, 15.511] | 0.000 [0.000, 0.000] |
| persistent-single | 5x | R8 | -0.152 [-0.393, 0.090] | 0.849 [0.653, 1.103] | -2.344 [-8.984, 4.297] | 19.010 [14.441, 23.580] | 9.115 [-9.593, 27.823] | -8.000 [-8.000, -8.000] |
| persistent-single | 5x | R8-Conflict | -0.141 [-0.378, 0.095] | 0.856 [0.664, 1.105] | -1.562 [-7.806, 4.681] | 19.010 [14.441, 23.580] | 4.427 [-12.244, 21.098] | -4.000 [-4.000, -4.000] |
| persistent-single | 10x | R8 | 0.014 [-0.228, 0.256] | 1.006 [0.713, 1.418] | -3.125 [-11.786, 5.536] | 36.979 [29.453, 44.505] | 3.125 [-16.442, 22.692] | -16.000 [-16.000, -16.000] |
| persistent-single | 10x | R8-Conflict | -0.066 [-0.421, 0.289] | 0.977 [0.593, 1.609] | -0.911 [-13.775, 11.952] | 36.979 [29.453, 44.505] | 5.469 [-23.041, 33.979] | -8.000 [-8.000, -8.000] |
| contested-fresh | 5x | R8 | -0.007 [-0.334, 0.320] | 1.103 [0.558, 2.180] | 4.557 [-9.077, 18.192] | 26.302 [19.086, 33.518] | 15.365 [6.299, 24.430] | 0.000 [0.000, 0.000] |
| contested-fresh | 5x | R8-Conflict | -0.307 [-0.684, 0.069] | 0.747 [0.588, 0.950] | -5.599 [-10.102, -1.096] | 26.302 [19.086, 33.518] | 0.781 [-13.277, 14.839] | 0.000 [0.000, 0.000] |
| contested-fresh | 10x | R8 | -0.089 [-0.290, 0.113] | 0.908 [0.733, 1.125] | -0.911 [-5.169, 3.346] | 41.146 [34.532, 47.759] | 5.990 [-7.268, 19.247] | 0.000 [0.000, 0.000] |
| contested-fresh | 10x | R8-Conflict | -0.083 [-0.462, 0.296] | 0.962 [0.651, 1.422] | -2.474 [-9.183, 4.235] | 41.146 [34.532, 47.759] | 1.042 [-7.738, 9.821] | 0.000 [0.000, 0.000] |
| contested-repeated-stale | 5x | R8 | -0.200 [-0.345, -0.056] | 0.782 [0.660, 0.928] | -3.776 [-9.249, 1.697] | 21.615 [16.184, 27.045] | 3.646 [-3.128, 10.420] | 0.000 [0.000, 0.000] |
| contested-repeated-stale | 5x | R8-Conflict | -0.129 [-0.302, 0.043] | 0.853 [0.681, 1.070] | -3.516 [-7.099, 0.068] | 21.615 [16.184, 27.045] | 5.208 [-3.448, 13.864] | 0.000 [0.000, 0.000] |
| contested-repeated-stale | 10x | R8 | -0.238 [-0.603, 0.127] | 0.803 [0.590, 1.094] | -2.344 [-12.584, 7.896] | 39.583 [33.304, 45.863] | 3.125 [-18.948, 25.198] | 0.000 [0.000, 0.000] |
| contested-repeated-stale | 10x | R8-Conflict | -0.289 [-0.734, 0.156] | 0.777 [0.620, 0.975] | -4.557 [-11.001, 1.886] | 39.583 [33.304, 45.863] | 2.344 [-15.400, 20.088] | 0.000 [0.000, 0.000] |

### Held-out raw JSON SHA-256

- `377908d0cdc849070cef1c4ee97cfa8d20643100c1568b99e250095e73df12d3`  `held-out-601.json`
- `dab5c5a1483923d6a8b3242c3917c3d219b5bbc7aee542e8a26addd79f0b17c4`  `held-out-612.json`
- `76ca2b9ac4c2d3d68bdbf683cbee84688444a956abf8da1e6fd96fe39cf792ec`  `held-out-623.json`
- `b5d2681b877da634916ba9a6a4e89e6842ddd5453de98eec8557989671314798`  `held-out-634.json`
- `d44fcf2335eac50b5109482c016feab2d2b2652e56dba86f76ec9ef8ef4d036c`  `held-out-645.json`
- `1cb2b2389f18c65a9afdeae1e68523e5c7e5558fa40afc74cad5f7079aca7305`  `held-out-656.json`

## Verification and reproduction

The [preregistration](distraction-bpe-general-conflict-preregistration.md) records the development sweep on `11, 22, 33` and the two-observation threshold. An independent comparison against the base commit confirmed that the BPE merges, training text, and probe panels were identical for all nine original development fixtures. The held-out runner rejected seed `599` and rejected the base SHA when supplied as the freeze SHA.

All 108 combinations of seed, regime and arm passed the four-cycle partition-label invariance audit. The schedule, model weights, optimizer and runtime state matched after relabeling. The raw reporter also verified the paid optimizer and wake/sleep budgets. Windows PowerShell independently reproduced all six raw file digests. The standalone Host R WSL pytest run on the frozen code returned **141 passed in 1533.34s**. The post-freeze diff is limited to this report.

To reproduce, check out the frozen commit in Windows PowerShell. Then run from the checkout root in WSL:

```bash
export PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:$PATH
export MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache
export TMPDIR=/var/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=./src
mkdir -p runs/wave22-repro
freeze=57dd06b8134244d00d1d5f2a39918101dbfb917b
for seed in 601 612 623 634 645 656; do
  ~/tmt-venv-cpu/bin/python scripts/run_distraction_conflict.py run \
    --split held-out --seed "$seed" --freeze-commit "$freeze" \
    --output "runs/wave22-repro/held-out-$seed.json"
done
~/tmt-venv-cpu/bin/python scripts/run_distraction_conflict.py report runs/wave22-repro/held-out-*.json
~/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider
```

The recorded raw JSON is in ignored `runs/wave22/`. Reproductions record new elapsed times and will have their own digests.
