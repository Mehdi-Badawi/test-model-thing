# Wave 61 preregistration · D#41 × D#49 × I#48 × D#52

Certified base e58ef9e9729b2bb5854ba57b4555a02e0a243709. Wave 60 reached 100.00% (918/918) beyond-window recall on one seed under zero-position-cue symmetry with a tied ResHead and real V=1025 BPE, while 6 of 8 seeds stayed in the initial Soft-KV saddle at a 37.93% mean. Wave 61 tests two zero-supervision barriers to leaving that saddle as a true 2x2 factorial. Factor A is sharp cosine read-write addressing with a learnable read temperature. Factor B is a sparse admission-gate bias plus an unsupervised Switch-style slot load-balance loss.

## Arms and factors

| Arm | Factor A (cosine) | Factor B (sparse + balance) | Total / backbone parameters | Associative bytes |
| --- | :---: | :---: | ---: | ---: |
| pure_gdn_untied | n/a | n/a | 31,087 / 1,334 | 0 |
| reshead_soft_kv_s16_w60_ref | off | off | 16,988 / 1,459 | 1,528 |
| reshead_soft_kv_s16_cosine_read | on | off | 16,989 / 1,460 | 1,528 |
| reshead_soft_kv_s16_sparse_balance | off | on | 16,988 / 1,459 | 1,528 |
| reshead_soft_kv_s16_cosine_sparse_balance (primary) | on | on | 16,989 / 1,460 | 1,528 |
| sup_inplace_s16_reshead | oracle | oracle | 16,988 / 1,459 | 1,536 |

All four Soft-KV arms share the Wave 60 backbone, tied ResHead, six value channels, lexical-prefix query, recall-only memory bottleneck (weight 1.0, no auxiliary prose loss) and the lag curriculum (64, 88, 156) with stage changes at 25% and 55% of updates. The curriculum is training-only. They are constructed from the same seeded random stream. The reference arm is bit-identical to the Wave 60 primary: parameters, loss and gradients were compared against the Wave 60 module and matched exactly.

Factor A applies a unit-norm query and unit-norm key on write, renormalizes the mass-normalized bank keys on read, and replaces the fixed 1/sqrt(16) read scale with softplus of one learnable scalar initialized so the scale starts at 4.0. It adds exactly one parameter and no state. Factor B replaces the admission-gate bias -1.2 by a sparser constant b_gate everywhere the gate is used, and adds on recall sequences only L_bal = lambda_bal * (S * sum_s(p_bar_s^2) - 1), with S = 16, p_bar_s = sum(g * p_s) / (sum(g) + 1e-6) over batch and time, g = sigmoid(score + b_gate) and p the existing soft slot routing distribution. Prose windows never enter L_bal. No token ID, delimiter flag, admission, slot, entity, role or position label is used outside the supervised oracle.

## Data and training protocol

Each 159-token recall sequence contains twelve nonoverlapping K:V. quartets, eight distinct keys and four revisions. The eligible lag range is 16-156 and beyond-window recall pools lags 25-156. Evaluation uses 1,024 balanced episodes per cell shared across arms within seed. The tokenizer, prose documents, overlap exclusion and unigram and bigram baselines are the Wave 56 and Wave 60 protocol, with held-out prose of 3,374 bytes. Adam uses learning rate 0.005, betas 0.9 and 0.999, epsilon 1e-8 and disabled bias correction for all six arms. Each update uses eight recall episodes and 12 prose windows of 24 next-token targets.

- Timing and calibration seeds (8887001, 8887012, 8887023).
- Untrained control seeds (8887101, 8887112, 8887123), ceiling 45% across registered recall metrics.
- Key-blind fit and test seeds (8887201, 8887212), ceiling 30% for the position-only, position-then-value and full-context readers and 35% for the cutoff-aware reader.
- Held-out seeds (9999001, 9999012, 9999023, 9999034, 9999045, 9999056, 9999067, 9999078).

## Development calibration

Mode prereg first probes all six arms on all three development seeds for 160 updates, using the first Factor B grid cell for the two Factor B arms. Each per-arm projection averages the measured nontraining wall cost and the training time scaled to the candidate horizon, and dispatches 48 cells to two workers. Choose the largest multiple of 100 in [1,200, 1,600] with projected wall time at most 1,950 s. Abort before freeze if none qualifies. A hard wall cap of 2,400 s applies to the held-out run.

Then search b_gate in {-2.4, -3.0} by lambda_bal in {0.25, 1.0} on the primary arm and the three development seeds at 900 updates per cell (12 cells). Select maximum mean beyond-window recall, with lower mean development prose BPB as the tie-breaker and grid order breaking exact ties. The chosen constants are hardcoded in the frozen model. Held-out never reads the calibration artifact.

## Held-out decision and contrasts

The primary passes only if all hold: mean 25-156 recall at least 0.65; at most two of eight seeds below 0.40; a positive paired recall gain with Holm p < 0.05 against both pure_gdn_untied and the Wave 60 reference; and a one-sided paired 90% prose BPB upper bound (mean plus t(0.90, 7) times the standard error) of at most +0.05 BPB against both. Every paired test uses eight seed differences (df = 7).

The recall family has twelve contrasts by eight endpoints (25-156, 16-24, 25-64, 65-104, 105-156, Latest-4, Stale-4, Latest-2), 96 two-sided tests with Holm adjustment. Prose BPB has its own twelve-test family. With A0B0 the reference, A1B0 cosine, A0B1 sparse-balance and A1B1 the primary, the registered contrasts are:

- Pairwise: primary - reference, primary - pure, cosine - reference, sparse-balance - reference, primary - cosine, primary - sparse-balance, reference - pure, oracle - primary, oracle - reference.
- Factorial: cosine main effect ((A1B0 + A1B1) - (A0B0 + A0B1)) / 2, sparse-balance main effect ((A0B1 + A1B1) - (A0B0 + A1B0)) / 2, and interaction (A1B1 - A0B1) - (A1B0 - A0B0).

## Freeze and audit

The freeze is a clean direct child of the certified base adding only this preregistration, the model, runtime, runner and regression tests. One locked held-out execution uses a 2,400 s wall cap and two workers under nice -n 10. Controls and calibration are bound to the lock. The journal retains raw integer recall counts, prose nats and byte counts for all cells and a canonical run manifest. A late publication removes the output and truncates and syncs the journal to its last cell boundary.

The report-only direct child adds exactly one file and pins the journal and payload SHA-256. The audit requires the freeze to be an ancestor of HEAD, every frozen file unchanged, a strict bool for verify_published at every entry point, the pinned digests, a byte-exact independent reconstruction and independent Student-t and Holm p-values to 1e-12. Sequence tests mutate future tokens and require exactly 0.0 change in prefix logits, memory logits and associative state, and compare streaming inference with sequence mode, in float32 and float64. Artifact tests run under root and nobody with umasks 0077 and 0022. The six registered files must be LF, BOM-free and mode 0644.

The WSL1 checkout is `/var/tmp/tmt-w61` and the evidence root is `/var/tmp/tmt-w61-cosine-sparse-balance-held-out`. Run the idle gate before each Python invocation, from a shell script so its own command line does not match `pgrep`.

~~~bash
cd /var/tmp/tmt-w61
until ! pgrep -f 'pytest|run_w' >/dev/null; do sleep 15; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
python=/root/tmt-venv-cpu/bin/python
runner=scripts/run_w61_cosine_sparse_balance.py
archive=/var/tmp/tmt-w61-cosine-sparse-balance
~~~

Use `nice -n 10 "$python" "$runner" --mode prereg --workers 2 --out "$archive/calibration.json"` and the same with `--mode controls --out "$archive/controls.json"` before freeze. After checking out the clean freeze, run `nice -n 10 "$python" "$runner" --mode held-out --workers 2 --freeze "$(git rev-parse HEAD)"` once. After adding the report-only child, run `"$python" "$runner" --mode audit`. The nobody tests run in a private mount namespace (`unshare -m`) that bind-mounts only the checkout and `/root/tmt-venv-cpu` under a temporary `/root`.

## Development evidence

Controls LF SHA-256 `bfc8419cc18a5ba9dc31a25109d06e3d1b674791e3d6d0286d02beedbf14cb8b`
Calibration LF SHA-256 `65358d6350c98cb9fd67817ffa53ddd9d08ef5c68493b09b669419318db939c4`
Frozen selection `{"updates":1200,"b_gate":-3.0,"lambda_bal":1.0,"curriculum":[64,88,156],"projection":1864.932718799789}`

Calibration used two workers and finished in 550.651 s. The selected cell averaged 25.45% beyond-window recall and 3.524591 development prose BPB at 900 updates. Every grid cell stayed near the 25% chance level at 900 updates, so the selection is weakly informed and rests on small differences.

### Horizon projection

| Updates | Projected 48-cell wall seconds |
| ---: | ---: |
| 1200 | 1864.933 |
| 1300 | 2011.552 |
| 1400 | 2158.172 |
| 1500 | 2304.792 |
| 1600 | 2451.412 |

### Timing and calibration cells

| Phase | Seed | Arm | b_gate | lambda_bal | Beyond-window hits / total | Prose BPB | Last loss | Training s | Cell wall s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| timing | 8887001 | pure_gdn_untied | -1.2 | 0.0 | 227/921 | 3.584825 | 16.483513 | 7.450 | 9.528 |
| timing | 8887012 | pure_gdn_untied | -1.2 | 0.0 | 234/938 | 3.601156 | 15.957044 | 7.450 | 9.528 |
| timing | 8887023 | pure_gdn_untied | -1.2 | 0.0 | 229/923 | 3.640474 | 16.360413 | 7.498 | 9.694 |
| timing | 8887001 | reshead_soft_kv_s16_w60_ref | -1.2 | 0.0 | 227/921 | 3.607976 | 21.806259 | 10.782 | 15.946 |
| timing | 8887012 | reshead_soft_kv_s16_w60_ref | -1.2 | 0.0 | 233/938 | 3.640021 | 20.733253 | 9.420 | 14.623 |
| timing | 8887023 | reshead_soft_kv_s16_w60_ref | -1.2 | 0.0 | 230/923 | 3.609367 | 20.064806 | 10.026 | 15.336 |
| timing | 8887001 | reshead_soft_kv_s16_cosine_read | -1.2 | 0.0 | 226/921 | 3.611064 | 21.497910 | 10.876 | 16.376 |
| timing | 8887012 | reshead_soft_kv_s16_cosine_read | -1.2 | 0.0 | 233/938 | 3.611569 | 20.675079 | 10.339 | 16.126 |
| timing | 8887023 | reshead_soft_kv_s16_cosine_read | -1.2 | 0.0 | 228/923 | 3.593800 | 20.171709 | 10.586 | 16.247 |
| timing | 8887001 | reshead_soft_kv_s16_sparse_balance | -2.4 | 0.25 | 217/921 | 3.588676 | 21.728291 | 10.357 | 15.433 |
| timing | 8887012 | reshead_soft_kv_s16_sparse_balance | -2.4 | 0.25 | 233/938 | 3.632940 | 20.818878 | 11.256 | 16.321 |
| timing | 8887023 | reshead_soft_kv_s16_sparse_balance | -2.4 | 0.25 | 229/923 | 3.603656 | 20.236210 | 10.128 | 14.997 |
| timing | 8887001 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 227/921 | 3.578487 | 21.801085 | 11.803 | 17.428 |
| timing | 8887012 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 233/938 | 3.651596 | 19.784197 | 11.858 | 17.364 |
| timing | 8887023 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 227/923 | 3.596851 | 19.849611 | 11.565 | 17.138 |
| timing | 8887001 | sup_inplace_s16_reshead | -1.2 | 0.0 | 921/921 | 3.650498 | 13.827366 | 8.153 | 11.010 |
| timing | 8887012 | sup_inplace_s16_reshead | -1.2 | 0.0 | 938/938 | 3.648904 | 12.203323 | 8.214 | 10.528 |
| timing | 8887023 | sup_inplace_s16_reshead | -1.2 | 0.0 | 923/923 | 3.593581 | 11.545144 | 8.182 | 11.442 |
| search | 8887001 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 225/921 | 3.508078 | 18.725170 | 64.479 | 69.529 |
| search | 8887012 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 231/938 | 3.542826 | 18.819632 | 65.952 | 71.766 |
| search | 8887023 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 0.25 | 219/923 | 3.485547 | 19.232849 | 59.410 | 64.959 |
| search | 8887001 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 1.0 | 219/921 | 3.487568 | 18.740639 | 66.482 | 72.261 |
| search | 8887012 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 1.0 | 228/938 | 3.605481 | 18.642977 | 60.610 | 66.263 |
| search | 8887023 | reshead_soft_kv_s16_cosine_sparse_balance | -2.4 | 1.0 | 228/923 | 3.537441 | 18.984674 | 64.870 | 70.476 |
| search | 8887001 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 0.25 | 226/921 | 3.475554 | 18.126034 | 59.479 | 65.053 |
| search | 8887012 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 0.25 | 235/938 | 3.575590 | 18.585100 | 64.174 | 69.771 |
| search | 8887023 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 0.25 | 222/923 | 3.517841 | 19.195131 | 60.705 | 66.282 |
| search | 8887001 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 1.0 | 231/921 | 3.576176 | 18.402351 | 64.135 | 69.858 |
| search | 8887012 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 1.0 | 238/938 | 3.515661 | 18.753933 | 59.288 | 64.694 |
| search | 8887023 | reshead_soft_kv_s16_cosine_sparse_balance | -3.0 | 1.0 | 239/923 | 3.481935 | 19.005205 | 61.798 | 67.407 |

| b_gate | lambda_bal | Mean 25-156 | Prose BPB |
| ---: | ---: | ---: | ---: |
| -2.4 | 0.25 | 24.26% | 3.512150 |
| -2.4 | 1.0 | 24.26% | 3.543497 |
| -3.0 | 0.25 | 24.55% | 3.522995 |
| -3.0 | 1.0 | 25.45% | 3.524591 |

### Controls

Maximum untrained recall across the 18 cells was 31.82%. Key-blind beyond-window recall was 24.83% for position only, 25.40% for position then value, 25.40% for full context, and 27.52% for the cutoff-aware control.

~~~text
Published /var/tmp/tmt-w61-cosine-sparse-balance/controls.json with maximum untrained recall 31.82%
~~~

### Verification before freeze

Targeted pytest exit status 0.

~~~text
...............................................................s         [100%]
63 passed, 1 skipped in 13.59s
~~~

Full repository pytest exit status 1. Summary lines follow.

~~~text
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed, 4821 passed, 2 skipped, 1 warning in 1046.70s (0:17:26)
~~~

The optimizer trace assertion fails identically when run alone, with exit status 1, and also failed on the clean certified base in Wave 60.

~~~text
E       assert 20 <= 2
E        +  where 20 = len([None, None, None, None, None, None, ...])
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed in 0.21s
~~~
