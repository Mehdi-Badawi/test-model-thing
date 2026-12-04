# Wave 37b D#52 x D#41 report: made-up function-definition recall, AST validity and semantic equivalence

This is the report for the single held-out execution registered in [the preregistration](w37b-d52-d41-function-def-ast-recall-prereg.md). It replaces retired Wave 37a. The freeze commit is `565896b72bc92bf8763a5ab47c6799945878c507`, a direct child of the base `a1f64693db246e938c40bcdb194236f4fc7c889d`. The preregistration was not edited after the freeze. Every number below is read from `held_out.json`, which the runner built from the fsynced `held_out.rows.jsonl` journal and checked against its in-memory contrasts before publishing.

## Summary

Eight held-out seeds (`9371001` to `9371078`), four parameter-matched arms (37,354 to 37,487 parameters, spread 0.36%), 768 probes per arm, load and cell (8 seeds x 3 lags x 32 probes), three-byte greedy continuation of a made-up Python function.

- **Both bank arms recall and parse far above the dense arms.** Semantic equivalence is 0.83 to 0.87 for `summary_tree_kv`, 0.93 to 0.97 for `internal_robin_kv`, and 0.07 to 0.10 for `base_recurrent` and `context_swa` (chance for a twelve-body choice is 0.083). Every Robin-versus-dense and summary-versus-dense contrast in `recall`, `semantic_equiv` and `bpb` survives Holm correction (all raw and adjusted p below 0.0001 for recall and semantic equivalence, and 8 of 8 seeds in the same direction).
- **The Wave 37a failure is fixed.** `internal_robin_kv` now stores the stop byte with the operator and digit. It terminates in 96.7% to 100% of probes and its AST validity is exactly 1.000 in all four load and cell combinations. Its semantic equivalence equals its recall in every combination: whenever the first two bytes are right, the whole text parses and evaluates to the same function.
- **Robin versus summary is not resolved on recall or semantic equivalence.** Robin's seed-mean semantic equivalence is higher by 0.082 to 0.104 in all four combinations (wins over losses 5/2, 6/1, 4/2, 5/3 by seed), but the t intervals include zero in all four and the smallest Holm p is 0.40. The percentile bootstrap intervals exclude zero in two combinations before correction (load 0.00, both cells). That is a suggestive direction, not a decision.
- **Robin is clearly better on bits per byte.** `bpb` is lower than the summary arm by 0.32 to 0.44 bits in all four combinations (8 of 8 seeds, Holm p from 0.0002 to 0.0084). Part of this is the stop byte, which the summary arm writes less reliably.
- **AST validity does not separate the bank arms after correction.** Robin is 1.000 and summary is 0.962 to 0.965. The raw p values are 0.020 to 0.069 and the Holm p values are 0.49 to 1.00.
- **Robin spends more of its final bank on distractor code.** At load 0.40, 15.2% of Robin's valid slots at the first query point at code bytes against 5.5% for the summary arm (Holm p below 0.0001). The denominators differ (9,053 against 24,576 valid slots), because a unit bank holds fewer live slots than a 16-position block.
- The two dense arms are not distinguishable from each other on any metric (all four swa-minus-recurrent Holm p values are 1.0 for recall and semantic equivalence, and at least 0.37 for bits per byte), and their recall sits near the 0.083 chance level.

## What was run

One held-out execution on Host R WSL1 Ubuntu at niceness 10 with four spawned workers, `O_EXCL` lock, journal and `fsync`ed rows, and a link-based publication. Total wall-clock was **796.4 s (13.3 minutes)**: two rounds of four seeds, 374 to 393 s per seed (training 251 to 270 s). The preregistration expected about 9 to 12 minutes from measurements at one and three workers, so the expectation was 1 to 4 minutes low. Four-way contention slowed a seed by about 65% over its standalone dev time of 233 s, against about 15% at three workers. The run is below the 15 to 35 minute allowance and well below Wave 37a's 70 to 75 minutes per seed.

## Run facts

- freeze commit `565896b72bc92bf8763a5ab47c6799945878c507`, base `a1f64693db246e938c40bcdb194236f4fc7c889d`, mode `held_out`, seeds [9371001, 9371012, 9371023, 9371034, 9371045, 9371056, 9371067, 9371078]
- workers 4, niceness 10, wall-clock 796.4 s (13.3 min)
- hp {'updates': 100, 'batch_mult': 4, 'lr': 0.008, 'per_cell': 32, 'budget_weight': 4.0, 'target_rate': 0.12, 'hard_budget': True, 'cache_weight': 0.5, 'aligned_init': False, 'cutoff_milli': 0, 'threshold_milli': 925, 'margin_milli': 35}, bank {'window': 24, 'slots': 16, 'cutoff': 0.25, 'threshold': 0.925, 'margin': 0.035}
- parameters {'base_recurrent': 37487, 'context_swa': 37354, 'summary_tree_kv': 37426, 'internal_robin_kv': 37426, 'base': 20976, 'reader': 16450, 'spread': 0.003560528992878942}

| seed | seconds | training seconds | recurrent width | swa width | admitted types | cutoff |
|---|---|---|---|---|---|---|
| 9371001 | 389.1 | 263.3 | 51 | 43 | 7 | 0.2624 |
| 9371012 | 374.3 | 250.7 | 51 | 43 | 7 | 0.2687 |
| 9371023 | 391.4 | 269.0 | 51 | 43 | 7 | 0.2577 |
| 9371034 | 386.7 | 262.2 | 51 | 43 | 7 | 0.2640 |
| 9371045 | 386.1 | 263.5 | 51 | 43 | 7 | 0.2587 |
| 9371056 | 381.7 | 260.8 | 51 | 43 | 7 | 0.2607 |
| 9371067 | 392.8 | 269.7 | 51 | 43 | 7 | 0.2669 |
| 9371078 | 385.3 | 263.7 | 51 | 43 | 7 | 0.2669 |

## Pooled rates and seed means (disclosure)

Seed mean is the test statistic. Pooled is the ratio of summed counts over 8 seeds x 3 lags x 32 probes = 768 probes per row.

| load | cell | arm | recall seed-mean | recall pooled | ast seed-mean | semantic seed-mean | semantic pooled | terminated pooled | bpb seed-mean | bank hit pooled | acc given hit pooled | pointer ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | recurrent | 0.082 | 0.082 | 1.000 | 0.082 | 0.082 | 1.000 | 1.280 | n/a | n/a |  |
| 0.0 | unrevised | swa | 0.092 | 0.092 | 1.000 | 0.092 | 0.092 | 1.000 | 1.262 | n/a | n/a |  |
| 0.0 | unrevised | summary | 0.908 | 0.908 | 0.965 | 0.874 | 0.874 | 0.875 | 0.635 | 1.000 | 0.908 | 768 |
| 0.0 | unrevised | robin | 0.964 | 0.964 | 1.000 | 0.964 | 0.964 | 1.000 | 0.215 | 1.000 | 0.964 | 750 |
| 0.0 | revised | recurrent | 0.073 | 0.073 | 1.000 | 0.073 | 0.073 | 1.000 | 1.281 | n/a | n/a |  |
| 0.0 | revised | swa | 0.073 | 0.073 | 1.000 | 0.073 | 0.073 | 1.000 | 1.264 | n/a | n/a |  |
| 0.0 | revised | summary | 0.910 | 0.910 | 0.962 | 0.866 | 0.866 | 0.868 | 0.642 | 1.000 | 0.910 | 768 |
| 0.0 | revised | robin | 0.970 | 0.970 | 1.000 | 0.970 | 0.970 | 1.000 | 0.204 | 1.000 | 0.970 | 754 |
| 0.4 | unrevised | recurrent | 0.103 | 0.103 | 1.000 | 0.103 | 0.103 | 1.000 | 1.257 | n/a | n/a |  |
| 0.4 | unrevised | swa | 0.092 | 0.092 | 1.000 | 0.092 | 0.092 | 0.995 | 1.258 | n/a | n/a |  |
| 0.4 | unrevised | summary | 0.908 | 0.908 | 0.962 | 0.863 | 0.863 | 0.863 | 0.653 | 1.000 | 0.908 | 768 |
| 0.4 | unrevised | robin | 0.945 | 0.945 | 1.000 | 0.945 | 0.945 | 0.974 | 0.301 | 1.000 | 0.945 | 733 |
| 0.4 | revised | recurrent | 0.076 | 0.076 | 1.000 | 0.076 | 0.076 | 1.000 | 1.285 | n/a | n/a |  |
| 0.4 | revised | swa | 0.083 | 0.083 | 1.000 | 0.083 | 0.083 | 0.997 | 1.272 | n/a | n/a |  |
| 0.4 | revised | summary | 0.875 | 0.875 | 0.965 | 0.832 | 0.832 | 0.831 | 0.661 | 1.000 | 0.875 | 768 |
| 0.4 | revised | robin | 0.927 | 0.927 | 1.000 | 0.927 | 0.927 | 0.967 | 0.345 | 1.000 | 0.927 | 720 |

Code-write rate (final slot occupancy at load 0.40 and 0.00):

| load | arm | valid slots | code slots | pooled rate |
|---|---|---|---|---|
| 0.0 | summary | 24576 | 0 | 0.0000 |
| 0.0 | robin | 7680 | 0 | 0.0000 |
| 0.4 | summary | 24576 | 1348 | 0.0549 |
| 0.4 | robin | 9053 | 1373 | 0.1517 |

## Holm-Bonferroni tables (paired t, df = 7)

### recall (24 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | 0.056 | [-0.052, 0.164] | [-0.022, 0.143] | 0.2617 | 1.0000 | 0.056 | 4/4 |
| 0.0 | unrevised | robin - swa | 0.871 | [0.840, 0.902] | [0.846, 0.893] | <0.0001 | <0.0001 * | 0.871 | 8/0 |
| 0.0 | unrevised | robin - recurrent | 0.882 | [0.843, 0.920] | [0.849, 0.908] | <0.0001 | <0.0001 * | 0.882 | 8/0 |
| 0.0 | unrevised | summary - swa | 0.815 | [0.698, 0.932] | [0.720, 0.896] | <0.0001 | <0.0001 * | 0.815 | 8/0 |
| 0.0 | unrevised | summary - recurrent | 0.826 | [0.723, 0.928] | [0.745, 0.900] | <0.0001 | <0.0001 * | 0.826 | 8/0 |
| 0.0 | unrevised | swa - recurrent | 0.010 | [-0.021, 0.042] | [-0.012, 0.038] | 0.4608 | 1.0000 | 0.010 | 3/4 |
| 0.0 | revised | robin - summary | 0.060 | [-0.034, 0.153] | [-0.008, 0.138] | 0.1733 | 1.0000 | 0.060 | 4/3 |
| 0.0 | revised | robin - swa | 0.897 | [0.869, 0.925] | [0.875, 0.917] | <0.0001 | <0.0001 * | 0.897 | 8/0 |
| 0.0 | revised | robin - recurrent | 0.897 | [0.876, 0.919] | [0.879, 0.913] | <0.0001 | <0.0001 * | 0.897 | 8/0 |
| 0.0 | revised | summary - swa | 0.837 | [0.758, 0.917] | [0.772, 0.902] | <0.0001 | <0.0001 * | 0.837 | 8/0 |
| 0.0 | revised | summary - recurrent | 0.837 | [0.743, 0.932] | [0.760, 0.905] | <0.0001 | <0.0001 * | 0.837 | 8/0 |
| 0.0 | revised | swa - recurrent | 0.000 | [-0.020, 0.020] | [-0.016, 0.014] | 1.0000 | 1.0000 | 0.000 | 4/3 |
| 0.4 | unrevised | robin - summary | 0.038 | [-0.080, 0.156] | [-0.049, 0.132] | 0.4747 | 1.0000 | 0.038 | 3/4 |
| 0.4 | unrevised | robin - swa | 0.853 | [0.806, 0.899] | [0.815, 0.885] | <0.0001 | <0.0001 * | 0.853 | 8/0 |
| 0.4 | unrevised | robin - recurrent | 0.842 | [0.791, 0.894] | [0.797, 0.876] | <0.0001 | <0.0001 * | 0.842 | 8/0 |
| 0.4 | unrevised | summary - swa | 0.815 | [0.717, 0.913] | [0.738, 0.885] | <0.0001 | <0.0001 * | 0.815 | 8/0 |
| 0.4 | unrevised | summary - recurrent | 0.805 | [0.709, 0.901] | [0.728, 0.872] | <0.0001 | <0.0001 * | 0.805 | 8/0 |
| 0.4 | unrevised | swa - recurrent | -0.010 | [-0.038, 0.017] | [-0.034, 0.009] | 0.3943 | 1.0000 | -0.010 | 2/4 |
| 0.4 | revised | robin - summary | 0.052 | [-0.105, 0.209] | [-0.060, 0.182] | 0.4584 | 1.0000 | 0.052 | 4/3 |
| 0.4 | revised | robin - swa | 0.844 | [0.784, 0.904] | [0.790, 0.884] | <0.0001 | <0.0001 * | 0.844 | 8/0 |
| 0.4 | revised | robin - recurrent | 0.852 | [0.794, 0.909] | [0.803, 0.891] | <0.0001 | <0.0001 * | 0.852 | 8/0 |
| 0.4 | revised | summary - swa | 0.792 | [0.654, 0.929] | [0.677, 0.885] | <0.0001 | <0.0001 * | 0.792 | 8/0 |
| 0.4 | revised | summary - recurrent | 0.799 | [0.651, 0.948] | [0.680, 0.901] | <0.0001 | <0.0001 * | 0.799 | 8/0 |
| 0.4 | revised | swa - recurrent | 0.008 | [-0.009, 0.025] | [-0.004, 0.022] | 0.3200 | 1.0000 | 0.008 | 3/3 |

### ast_valid (24 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | 0.035 | [0.006, 0.064] | [0.014, 0.059] | 0.0230 | 0.4930 | 0.035 | 7/0 |
| 0.0 | unrevised | robin - swa | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | unrevised | robin - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | unrevised | summary - swa | -0.035 | [-0.064, -0.006] | [-0.059, -0.016] | 0.0230 | 0.4930 | -0.035 | 0/7 |
| 0.0 | unrevised | summary - recurrent | -0.035 | [-0.064, -0.006] | [-0.060, -0.014] | 0.0230 | 0.4930 | -0.035 | 0/7 |
| 0.0 | unrevised | swa - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | revised | robin - summary | 0.038 | [-0.004, 0.079] | [0.009, 0.073] | 0.0691 | 1.0000 | 0.038 | 6/0 |
| 0.0 | revised | robin - swa | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | revised | robin - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | revised | summary - swa | -0.038 | [-0.079, 0.004] | [-0.072, -0.009] | 0.0691 | 1.0000 | -0.038 | 0/6 |
| 0.0 | revised | summary - recurrent | -0.038 | [-0.079, 0.004] | [-0.073, -0.009] | 0.0691 | 1.0000 | -0.038 | 0/6 |
| 0.0 | revised | swa - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | unrevised | robin - summary | 0.038 | [-0.000, 0.076] | [0.013, 0.070] | 0.0502 | 0.9032 | 0.038 | 6/0 |
| 0.4 | unrevised | robin - swa | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | unrevised | robin - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | unrevised | summary - swa | -0.038 | [-0.076, 0.000] | [-0.069, -0.013] | 0.0502 | 0.9032 | -0.038 | 0/6 |
| 0.4 | unrevised | summary - recurrent | -0.038 | [-0.076, 0.000] | [-0.070, -0.012] | 0.0502 | 0.9032 | -0.038 | 0/6 |
| 0.4 | unrevised | swa - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | revised | robin - summary | 0.035 | [0.007, 0.063] | [0.014, 0.059] | 0.0205 | 0.4930 | 0.035 | 6/0 |
| 0.4 | revised | robin - swa | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | revised | robin - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | revised | summary - swa | -0.035 | [-0.063, -0.007] | [-0.059, -0.016] | 0.0205 | 0.4930 | -0.035 | 0/6 |
| 0.4 | revised | summary - recurrent | -0.035 | [-0.063, -0.007] | [-0.057, -0.014] | 0.0205 | 0.4930 | -0.035 | 0/6 |
| 0.4 | revised | swa - recurrent | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |

### semantic_equiv (24 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | 0.090 | [-0.023, 0.202] | [0.008, 0.181] | 0.1006 | 0.7044 | 0.090 | 5/2 |
| 0.0 | unrevised | robin - swa | 0.871 | [0.840, 0.902] | [0.845, 0.893] | <0.0001 | <0.0001 * | 0.871 | 8/0 |
| 0.0 | unrevised | robin - recurrent | 0.882 | [0.843, 0.920] | [0.850, 0.909] | <0.0001 | <0.0001 * | 0.882 | 8/0 |
| 0.0 | unrevised | summary - swa | 0.781 | [0.659, 0.903] | [0.680, 0.868] | <0.0001 | <0.0001 * | 0.781 | 8/0 |
| 0.0 | unrevised | summary - recurrent | 0.792 | [0.680, 0.903] | [0.701, 0.868] | <0.0001 | <0.0001 * | 0.792 | 8/0 |
| 0.0 | unrevised | swa - recurrent | 0.010 | [-0.021, 0.042] | [-0.012, 0.036] | 0.4608 | 1.0000 | 0.010 | 3/4 |
| 0.0 | revised | robin - summary | 0.104 | [-0.000, 0.208] | [0.031, 0.188] | 0.0502 | 0.4017 | 0.104 | 6/1 |
| 0.0 | revised | robin - swa | 0.897 | [0.869, 0.925] | [0.872, 0.917] | <0.0001 | <0.0001 * | 0.897 | 8/0 |
| 0.0 | revised | robin - recurrent | 0.897 | [0.876, 0.919] | [0.880, 0.913] | <0.0001 | <0.0001 * | 0.897 | 8/0 |
| 0.0 | revised | summary - swa | 0.793 | [0.698, 0.888] | [0.720, 0.863] | <0.0001 | <0.0001 * | 0.793 | 8/0 |
| 0.0 | revised | summary - recurrent | 0.793 | [0.688, 0.898] | [0.708, 0.868] | <0.0001 | <0.0001 * | 0.793 | 8/0 |
| 0.0 | revised | swa - recurrent | 0.000 | [-0.020, 0.020] | [-0.016, 0.014] | 1.0000 | 1.0000 | 0.000 | 4/3 |
| 0.4 | unrevised | robin - summary | 0.082 | [-0.051, 0.215] | [-0.013, 0.197] | 0.1879 | 1.0000 | 0.082 | 4/2 |
| 0.4 | unrevised | robin - swa | 0.853 | [0.806, 0.899] | [0.814, 0.885] | <0.0001 | <0.0001 * | 0.853 | 8/0 |
| 0.4 | unrevised | robin - recurrent | 0.842 | [0.791, 0.894] | [0.797, 0.878] | <0.0001 | <0.0001 * | 0.842 | 8/0 |
| 0.4 | unrevised | summary - swa | 0.771 | [0.646, 0.896] | [0.665, 0.853] | <0.0001 | <0.0001 * | 0.771 | 8/0 |
| 0.4 | unrevised | summary - recurrent | 0.760 | [0.635, 0.886] | [0.648, 0.842] | <0.0001 | <0.0001 * | 0.760 | 8/0 |
| 0.4 | unrevised | swa - recurrent | -0.010 | [-0.038, 0.017] | [-0.033, 0.009] | 0.3943 | 1.0000 | -0.010 | 2/4 |
| 0.4 | revised | robin - summary | 0.095 | [-0.067, 0.257] | [-0.018, 0.229] | 0.2071 | 1.0000 | 0.095 | 5/3 |
| 0.4 | revised | robin - swa | 0.844 | [0.784, 0.904] | [0.792, 0.884] | <0.0001 | <0.0001 * | 0.844 | 8/0 |
| 0.4 | revised | robin - recurrent | 0.852 | [0.794, 0.909] | [0.803, 0.891] | <0.0001 | <0.0001 * | 0.852 | 8/0 |
| 0.4 | revised | summary - swa | 0.749 | [0.599, 0.899] | [0.633, 0.857] | <0.0001 | <0.0001 * | 0.749 | 8/0 |
| 0.4 | revised | summary - recurrent | 0.757 | [0.595, 0.918] | [0.620, 0.872] | <0.0001 | <0.0001 * | 0.757 | 8/0 |
| 0.4 | revised | swa - recurrent | 0.008 | [-0.009, 0.025] | [-0.004, 0.021] | 0.3200 | 1.0000 | 0.008 | 3/3 |

### bpb (24 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | -0.421 | [-0.563, -0.278] | [-0.531, -0.317] | 0.0002 | 0.0015 * | -0.421 | 0/8 |
| 0.0 | unrevised | robin - swa | -1.047 | [-1.116, -0.978] | [-1.090, -0.990] | <0.0001 | <0.0001 * | -1.047 | 0/8 |
| 0.0 | unrevised | robin - recurrent | -1.065 | [-1.132, -0.999] | [-1.108, -1.007] | <0.0001 | <0.0001 * | -1.065 | 0/8 |
| 0.0 | unrevised | summary - swa | -0.626 | [-0.745, -0.508] | [-0.699, -0.526] | <0.0001 | <0.0001 * | -0.626 | 0/8 |
| 0.0 | unrevised | summary - recurrent | -0.645 | [-0.781, -0.508] | [-0.731, -0.529] | <0.0001 | 0.0001 * | -0.645 | 0/8 |
| 0.0 | unrevised | swa - recurrent | -0.018 | [-0.041, 0.004] | [-0.034, 0.000] | 0.0941 | 0.3765 | -0.018 | 1/7 |
| 0.0 | revised | robin - summary | -0.438 | [-0.545, -0.332] | [-0.533, -0.371] | <0.0001 | 0.0002 * | -0.438 | 0/8 |
| 0.0 | revised | robin - swa | -1.060 | [-1.116, -1.003] | [-1.102, -1.014] | <0.0001 | <0.0001 * | -1.060 | 0/8 |
| 0.0 | revised | robin - recurrent | -1.077 | [-1.121, -1.034] | [-1.108, -1.042] | <0.0001 | <0.0001 * | -1.077 | 0/8 |
| 0.0 | revised | summary - swa | -0.622 | [-0.733, -0.510] | [-0.691, -0.522] | <0.0001 | <0.0001 * | -0.622 | 0/8 |
| 0.0 | revised | summary - recurrent | -0.639 | [-0.755, -0.523] | [-0.707, -0.538] | <0.0001 | <0.0001 * | -0.639 | 0/8 |
| 0.0 | revised | swa - recurrent | -0.017 | [-0.041, 0.006] | [-0.036, 0.001] | 0.1293 | 0.3880 | -0.017 | 3/5 |
| 0.4 | unrevised | robin - summary | -0.351 | [-0.492, -0.211] | [-0.453, -0.236] | 0.0006 | 0.0036 * | -0.351 | 0/8 |
| 0.4 | unrevised | robin - swa | -0.957 | [-1.080, -0.834] | [-1.037, -0.851] | <0.0001 | <0.0001 * | -0.957 | 0/8 |
| 0.4 | unrevised | robin - recurrent | -0.956 | [-1.079, -0.833] | [-1.040, -0.851] | <0.0001 | <0.0001 * | -0.956 | 0/8 |
| 0.4 | unrevised | summary - swa | -0.606 | [-0.712, -0.500] | [-0.673, -0.511] | <0.0001 | <0.0001 * | -0.606 | 0/8 |
| 0.4 | unrevised | summary - recurrent | -0.605 | [-0.729, -0.480] | [-0.682, -0.497] | <0.0001 | 0.0001 * | -0.605 | 0/8 |
| 0.4 | unrevised | swa - recurrent | 0.001 | [-0.035, 0.038] | [-0.025, 0.031] | 0.9312 | 0.9312 | 0.001 | 3/5 |
| 0.4 | revised | robin - summary | -0.316 | [-0.467, -0.165] | [-0.438, -0.206] | 0.0017 | 0.0084 * | -0.316 | 0/8 |
| 0.4 | revised | robin - swa | -0.926 | [-1.026, -0.826] | [-1.001, -0.844] | <0.0001 | <0.0001 * | -0.926 | 0/8 |
| 0.4 | revised | robin - recurrent | -0.940 | [-1.039, -0.841] | [-1.012, -0.861] | <0.0001 | <0.0001 * | -0.940 | 0/8 |
| 0.4 | revised | summary - swa | -0.610 | [-0.741, -0.479] | [-0.692, -0.493] | <0.0001 | 0.0001 * | -0.610 | 0/8 |
| 0.4 | revised | summary - recurrent | -0.624 | [-0.769, -0.479] | [-0.715, -0.500] | <0.0001 | 0.0002 * | -0.624 | 0/8 |
| 0.4 | revised | swa - recurrent | -0.014 | [-0.037, 0.010] | [-0.031, 0.006] | 0.2211 | 0.4422 | -0.014 | 2/6 |

### bank_hit (4 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.0 | revised | robin - summary | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | unrevised | robin - summary | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |
| 0.4 | revised | robin - summary | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 1.0000 | 1.0000 | 0.000 | 0/0 |

### acc_given_hit (4 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | unrevised | robin - summary | 0.056 | [-0.052, 0.164] | [-0.023, 0.145] | 0.2617 | 0.7852 | 0.056 | 4/4 |
| 0.0 | revised | robin - summary | 0.060 | [-0.034, 0.153] | [-0.007, 0.132] | 0.1733 | 0.6931 | 0.060 | 4/3 |
| 0.4 | unrevised | robin - summary | 0.038 | [-0.080, 0.156] | [-0.052, 0.137] | 0.4747 | 0.9168 | 0.038 | 3/4 |
| 0.4 | revised | robin - summary | 0.052 | [-0.105, 0.209] | [-0.060, 0.188] | 0.4584 | 0.9168 | 0.052 | 4/3 |

### code_write_rate (1 tests)

| load | cell | contrast | mean diff | t 95% CI | bootstrap 95% CI | raw p | Holm p | pooled diff | wins/losses |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | pooled | robin - summary | 0.097 | [0.087, 0.106] | [0.089, 0.104] | <0.0001 | <0.0001 * | 0.097 | 8/0 |

`*` marks Holm p below 0.05 within its family.

## Digests (LF SHA-256)

Freeze files (from the freeze commit blobs, recorded in the lock and `held_out.json`):

- `src/tmt/model/w37b_function_ast.py` `91d1a6ff0e2a426929e0c179b4cebd6de3f9773b1a541efd9a37857a109807ed`
- `src/tmt/runtime/w37b_function_def_recall.py` `4f6d2f28ade77c4f77d5741b5ae068e22cdda5c863ec7e89b15e0e5236700190`
- `scripts/run_w37b_function_def_recall.py` `f23bb08474190435a664e27d04b1bd07b5689922f99b894ffda7be5e88ff08c1`
- `test/runtime/test_w37b_function_def_recall.py` `24a382b4f1d759c91f618cd8ceff3067c8ade5792504e87830b19b38bc8d6c59`
- `docs/w37b-d52-d41-function-def-ast-recall-prereg.md` `d8b914fb7630a3795f048572d864ba8b2843f1eefc02046319ea34fe74d9a925`

Artifacts under `/var/tmp/tmt-w37b-d52-d41-function-def-ast-recall/`:

- `held_out.json` `c54e08d0c1140f40b8b7257b2df11f387beb0664243c105a4ef5c2d2c940c38c` (373834 bytes)
- `held_out.rows.jsonl` `9d1530dc85f3ff6cbfec58db79c970a4e4b7fd5d568e845777880dca33630933` (89762 bytes)
- `held_out_w37b.lock` `92b691e9ffc49b7c39e3152fdf1c4664a7b10efb3538da143ed30f74c5eddc2d` (1012 bytes)

## Disclosures and limitations

- **Small, equal training budget.** Every arm sees the same 100 updates of four streams. The dense arms were not tuned, and at lags 48, 72 and 96 (beyond their 40-byte attention window) they stay near chance. This says nothing about what a longer-trained recurrent model could do. The comparison supports "at this budget, the retrieval banks recall and the dense arms do not".
- **Different bank-hit definitions.** `bank_hit` is 1.000 for both bank arms in every cell, so all four contrasts are degenerate (0 wins, 0 losses, p = 1). The two arms define a hit differently (all three body positions in the 16 raw slots for `summary_tree_kv`; the unit start in the bank for `internal_robin_kv`), so equal retention is not an equal mechanism. `pointer_ok`, the number of probes whose first-query attention selects the latest body, is 768 of 768 for the summary arm in every cell and 720 to 754 of 768 for Robin (93.8% to 98.2%). Robin's pointer is wrong in 1.8% to 6.3% of probes, mostly at load 0.40, and its recall misses (3.0% to 7.3%) are somewhat more numerous than its pointer misses, so some misses come from a correct pointer.
- **Code-write rate.** The measure is final slot occupancy at the first query, not the offer rate of Waves 31 to 34, and its denominators differ between arms (9,053 valid slots for Robin against 24,576 for the summary arm at load 0.40). The 15.2% against 5.5% gap is real as measured, but it counts different things.
- **AST validity is near ceiling.** Any short arithmetic body parses, so the dense arms score exactly 1.000. The measure therefore separates arms only when an arm writes text that does not terminate or does not parse, which is the summary arm's 3.5% to 3.8% shortfall.
- **`semantic_equiv` can fall below `recall`.** That happens for the summary arm (recall 0.875 to 0.910, semantic 0.832 to 0.874) because it sometimes writes the right body without the newline. It does not happen for Robin.
- **Seven degrees of freedom, one recipe.** The eight seeds share one training recipe and one hyperparameter set chosen on development seeds. Intervals describe seed-to-seed variation under that recipe. Where the t interval and the bootstrap interval disagree (Robin minus summary, semantic equivalence at load 0.00) both are shown and neither is preferred.
- **Pooled sensitivity.** Probe counts are equal across seeds, so each pooled difference equals the seed-mean difference and `pooled_sign_agrees` holds throughout. The column is a consistency check, not independent evidence.
- **The Robin reader's first read is learned attention.** The pointer is the reader's own argmax over the bank at the first query. The second and third reads follow that unit by position. This design was written for this wave after Wave 37a's failure, using development seed 11 and then 22 and 33, and no held-out seed was used. It is this wave's reading of the internal Robin design, and no witness gate exists in the repository at the base, so none was added.
- **Timing.** The held-out run took 13.3 minutes, above the preregistered 9 to 12 minute estimate and below the 15 to 35 minute allowance.
- **Verification scope on Host R.** Only `test/runtime/test_w37b_function_def_recall.py` was run on Host R (269 passed in 84.6 s on the freeze commit before the held-out run). Full-suite verification is deferred to the native Linux VPS cross-family audit, and no claim is made about the rest of the repository beyond the additive check that every existing file has a zero-byte diff.
- **Retired Wave 37a.** Its seeds (`3589001` to `3589078`), directory, lock and four partial seeds were not used and are not compared with here.

## Post-Audit Remediation Note 1

Appended after the cross-family audit `VPS-AUDIT-CODEX-W37B-D52-D41-FUNCTION-DEF-AST` (0 Critical, 0 High, 3 Medium, 4 Low). Lines 1 to 243 above are byte-identical to the reported commit `223f908a3830965a16ed68190a203c48c67a2378`. The held-out benchmark was not rerun, the preregistration and `src/tmt/model/w37b_function_ast.py` are unchanged, and no number above was recomputed. This note corrects wording and records two code hardenings.

### M1. "Equal budget" means equal backbone updates, not an equal recipe

"Equal training budget" above means that every arm takes the same 100 backbone updates on the same four streams. It does not mean an identical recipe. The two bank arms (`summary_tree_kv`, `internal_robin_kv`) add a 16-slot sparse backbone and a separate 16-slot reader. The reader receives 25 representation updates and 24 distillation updates beyond the 100 backbone updates. The dense arms (`base_recurrent`, `context_swa`) receive none of these. The parameter counts are matched within 0.36%, but training compute and recipe are not.

Two controls are missing, and the comparison does not support a claim that the retrieval mechanism, rather than the added recipe, produces the gap:

- there is no sparse-backbone-only control (the 16-slot backbone without the trained reader);
- there is no untrained deterministic exact-prefix copy control. In a read-only development check on seed `11` (not a held-out seed), such a copy scored 384 of 384 semantic matches across loads, cells and lags. That shows the task is solvable by exact retrieval and says the bank arms' 0.83 to 0.97 is a trained approximation of a copy, not a ceiling that only a learned bank can reach.

### L4. Retracted parsing and newline claims

The first summary bullet says both bank arms "recall and parse far above the dense arms". The parsing half is retracted. Both dense arms also have AST validity 1.000, so parsing does not separate the bank arms from the dense arms; only recall, semantic equivalence and bits per byte do. The scorer also accepts a valid expression followed by a space with no newline, so a high termination, recall or semantic rate does not show that the model wrote the stop byte. The aggregate termination, recall and semantic rates do not establish per-probe causal attribution of the stop byte (including the Wave 37a fix described above), because no probe-level ablation of the stop byte was run.

### L5. Pointer diagnostics

`pointer_ok` is not one measurement across arms. For `summary_tree_kv`, 768 of 768 counts block hits (the latest body is in the retrieved block), not that the first query's attention selected it. For `internal_robin_kv`, a null argmax disables the follow-up pointer chain, while the step-1 prediction still uses the soft attention mixture, so a probe can be correct without a valid pointer and a pointer miss does not by itself force a recall miss. The Disclosures bullet "Different bank-hit definitions" is amended accordingly.

### L6. Executable protocol differs from the preregistration in two ways

- **Lag.** The registered lags 48, 72 and 96 are measured from the operator, two bytes before the terminating newline. The actual distances to the newline are 46, 70 and 94 bytes. All remain beyond the 40-byte sliding-window attention of `context_swa`.
- **Teacher-forced BPB.** The executable scores bits per byte over 257 logits, including the reserved stop ID 256. The preregistration (line 75) specifies a 256-way next-byte distribution. The reported `bpb` values are therefore not on exactly the registered 256-way scale, and they are comparable across arms but not to a 256-way figure.

The preregistration was not edited to match.

### L7. Pooled code occupancy denominators

Equal probe counts weight seeds equally for fixed-denominator metrics such as recall, so a pooled recall difference equals the seed-mean difference. Pooled code occupancy is different: its denominator is the number of valid slots, which varies across seeds for `internal_robin_kv`. The pooled rate therefore weights seeds by valid slot count, and agreement with the seed-mean rate to three decimal places does not establish exact equality. The "Pooled sensitivity" bullet above holds exactly only for the fixed-denominator metrics.

### M2. Journal recovery and malformed records

After the audit, journal validation and recovery were tightened. Impossible records now raise `ValidationError` and the command line exits 2 with a stderr message, never an unhandled `AttributeError`:

- a `complete` payload on `mode="held_out"` without a freeze identity is rejected; `--publish-from-journal` now recovers the identity from the single-use lock and rejects a lock without a complete identity (40-character commit, all registered file digests, held-out seeds);
- `params` must carry exactly the four arm counts, `base`, `reader` and `spread` as positive integers and a float spread that equals the spread of the arm counts and is within tolerance;
- each `bank` record must be a mapping with exactly the five registered counts (so `"bank": null` is rejected), and `valid_slots` may not exceed 16 slots per probe.

The held-out artifacts were not regenerated. The published `held_out.json` records its own freeze identity, and no recorded value changes.

### M3. Artifact root ownership

A missing artifact root is now created with mode `0700`. Any existing root must be a real directory (not a symlink), owned by the effective user, and not writable by group or others, or the run (or journal publication) stops with `ValidationError` and exit 2.

### Changed files and verification scope

Only `src/tmt/runtime/w37b_function_def_recall.py`, `test/runtime/test_w37b_function_def_recall.py` and this report changed. The Digests section above lists the freeze-time digests and stays as recorded. Post-remediation LF SHA-256:

- `src/tmt/runtime/w37b_function_def_recall.py` `9b3f2df762fdc229414788cec521e5d6a27ae8dcd44776cd565892481c32e45b`
- `test/runtime/test_w37b_function_def_recall.py` `529eca36e946632be681a34a8eeef98ef1ba47ce1243b4635696a81c0e2add49`

Only `test/runtime/test_w37b_function_def_recall.py` was run on Host R WSL1 (310 passed). Full-suite verification (1,731 or more tests) is deferred to the native Linux VPS cross-family re-audit.

## Post-Audit Remediation Note 2

Closes the second Codex re-audit (0 Critical, 0 High, 2 Medium, 2 Low). The held-out benchmark was not rerun, and no recorded value changes. Lines 1 to 298 above stay intact.

### M1. Strict journal validation

`load_journal` raises `JournalError` (a `ValidationError`) for unreadable or undecodable journals. `_require_complete_rows` now requires every seed's `params` to equal the first seed's in both value and type (a float count such as `100.0` no longer passes as `100`). It rejects an `ubits` that cannot become a finite float, including integers such as `10**400` that overflow, so the CLI exits 2 with a stderr diagnostic. It also enforces the scorer invariants of `_score_line`: `0 <= exact <= semantic <= ast <= n`, `exact + obsolete <= n`, `obsolete == 0` on `unrevised` cells, and on bank arms `hit_correct <= hits`, `hit_correct <= exact` and `exact - hit_correct <= n - hits`.

### M2. Strict freeze identity

`recover_freeze` and the held-out `_build_payload` share one helper. The commit must match `[0-9a-f]{40}` and every `lf_sha256` digest must match `[0-9a-f]{64}`.

### L3. Auxiliary losses in both bank arms

Both bank arms train a shared backbone that also carries write-budget and uniform-cache auxiliary losses (`src/tmt/runtime/w32_reader_alignment.py:41`). The equal-budget comparison therefore equalises backbone updates, not the set of loss terms alone.

### L4. Termination versus scoring

`terminated` counts a newline in the third generated byte directly. Exact, AST and semantic scoring can succeed without that trailing newline. The aggregate termination rates therefore leave the effect of storing the newline unresolved.

### Changed files and verification scope

Only `src/tmt/runtime/w37b_function_def_recall.py`, `test/runtime/test_w37b_function_def_recall.py` and this report changed. `docs/w37b-d52-d41-function-def-ast-recall-prereg.md` and `src/tmt/model/w37b_function_ast.py` are unchanged from the freeze, and lines 1 to 243 of this report keep LF SHA-256 `7cbdbc34ae55fb6ee4eb763f7be173177ae4d2836f9ed31a6fd17171f8978ad5`. Post-remediation LF SHA-256:

- `src/tmt/runtime/w37b_function_def_recall.py` `274a658b9c0d57790a4fe688393d0c58126d047d7b2193dd33752ad94277273a`
- `test/runtime/test_w37b_function_def_recall.py` `adcc035ea6fff9e8fbc67e434f67da32993314e77a6035e23f301c262d5c6e88`

Only `test/runtime/test_w37b_function_def_recall.py` was run on Host R WSL1 (331 passed). Full-suite verification is deferred to the Linux VPS re-audit.

## Verification Note 3 — Scorer Invariant & JSON Boundary Guards

Closes the three remaining findings of `VPS-REAUDIT2-CODEX-W37B` (0 Crit / 0 High / 1 Med / 2 Low) without re-running held-out; the frozen scorer, prereg, `w37b_function_ast.py` and `i48_benchmark.py` are unchanged.

- **M1.** `_score_line` reads `exact` from the first `len(body)` bytes but `ast` and `semantic` from the whole line up to the newline, so `*12` against gold `*1` scores `exact=1, terminated=0, ast=1, semantic=0`. The journal check `exact <= semantic` therefore rejected valid rows, including the committed `summary` / load `0.0` / unrevised rates in this report (`exact` 0.908 > `semantic` 0.874). It is replaced by the invariants the scorer guarantees: `semantic <= ast <= n` and `exact + terminated - n <= semantic` (an exact, terminated probe is the gold line itself).
- **L1.** `load_journal` and `recover_freeze` now also catch `RecursionError` from deeply nested JSON and raise `JournalError`.
- **L2.** Parameter counts must convert to a finite float and `parameter_spread` is guarded against `OverflowError`; `ubits` is bounded by `n * GENERATED * 40 * MICRO` (40 >= -log2(1e-12), the per-byte clip in `_bits`), so `10**308` can no longer overflow `paired_t_summary`.

Tests added for the real `_score_line` on `*12` vs `*1`, accepted `exact > semantic` (0.908 / 0.874 counts) and rejected true impossibilities, nested JSON in both readers (depth 2000 and 200000), and `10**400` params / `10**308` ubits through `_require_complete_rows` and `rebuild_from_journal`.

- `src/tmt/runtime/w37b_function_def_recall.py` `7fd48fc80f1a596d2213e7f568c0fa13eaf631780dcfcb06f047db121d0c4487`
- `test/runtime/test_w37b_function_def_recall.py` `e6249c131721a755ffd63bb336f20afe148c2b9d212f12fc170c0d1a95c4a51a`

Only `test/runtime/test_w37b_*.py` was run on Host R WSL1. Full-suite verification stays deferred to the Linux VPS re-audit.

## Verification Note 4 — Complete Scorer Polytope, Registered Parameter Match & Fixture Clarification

This note addresses the three remaining findings from `VPS-REAUDIT3-CODEX-W37B` (0 critical, 0 high, 1 medium, 2 low). Verification used synthetic fixtures and fresh model construction on a development seed. The held-out experiment was not rerun.

- **M1.** For a cell of size `n`, journal validation enforces `0 <= semantic <= ast <= n`, `exact + terminated - n <= semantic`, `obsolete + terminated - n <= ast - semantic`, and `exact + obsolete + terminated - n <= ast`. Exact and obsolete prefixes are disjoint, and unrevised probes have no obsolete hits. All 12 registered bodies parse, and every pair of distinct bodies differs under the semantic scorer. A terminated exact prefix is therefore semantic, while a terminated obsolete prefix is AST-valid and nonsemantic. Both groups draw from the same pool of at most `n - terminated` unterminated probes. The tests cover both requested counterexamples, an isolated violation of the joint bound, valid boundary tuples, and the published summary totals.
- **L1.** Each journal row requires the six integer counts registered on line 22 of the preregistration and a spread exactly equal to the arm calculation (`133 / 37354`). Both direct validation and journal reconstruction reject uniformly huge counts and off-by-one counts, even when the supplied spread matches the altered counts. The tests also reproduce the registered counts by constructing fresh models.
- **L2.** Verification Note 3's `0.908` and `0.874` are the rounded published rates for exact recall (`697/768`) and semantic equivalence (`671/768`) for `summary_tree_kv` at load `0.0`, unrevised, pooled across 768 probes. The unit-test fixture scales those rounded rates to synthetic counts of `29/32` and `28/32` in a synthetic revised SWA cell. A separate synthetic pooled row checks the published exact, semantic, and AST-valid totals of `697`, `671`, and `672` out of `768`.

LF SHA-256 digests for this revision

- `src/tmt/runtime/w37b_function_def_recall.py` `07b52bbe262b3b241bcfa97c2862797ec2b8ab4e747137d5193bd07c1daaaac9`
- `test/runtime/test_w37b_function_def_recall.py` `afa94eacea063a20aedb05cc4db0cb0e1a25f092800fb9f5e5aaac596b5f6c39`

Targeted verification on Host R WSL1 passed all 355 tests under both `umask 0077` and `umask 0022`. Full-suite verification is deferred to the Linux VPS re-audit.
