# Wave 60 preregistration · D#41 × D#49 × I#48 × D#52

Certified base e58ef9e9729b2bb5854ba57b4555a02e0a243709. Wave 59 reported 71.71% beyond-window recall for seed 9997034, seven collapsed seeds at 900 updates, and a prose penalty with a paired 90% upper bound of +0.0678 BPB. Wave 60 tests whether training the associative output on recall alone helps separate long-lag recall from local prose modeling, and whether a short-to-long lag curriculum improves that separation.

## Arms and objectives

| Arm | Model and objective | Total / backbone parameters | Associative bytes |
| --- | --- | ---: | ---: |
| pure_gdn_untied | Two-block untied GDN, sparse recall and prose | 31,087 / 1,334 | 0 |
| reshead_soft_kv_s16_baseline | Tied ResHead and Soft-KV, sparse recall and prose | 16,988 / 1,459 | 1,528 |
| reshead_soft_kv_s16_mem_full | Baseline plus recall-memory and prose-memory CE | 16,988 / 1,459 | 1,528 |
| reshead_soft_kv_s16_mem_decoupled | Baseline plus recall-memory CE | 16,988 / 1,459 | 1,528 |
| reshead_soft_kv_s16_mem_decoupled_curr | Decoupled loss plus lag curriculum (primary) | 16,988 / 1,459 | 1,528 |
| sup_inplace_s16_reshead | Supervised in-place writer and address oracle | 16,988 / 1,459 | 1,536 |

The implementation uses Wave 56's GDN, Soft-KV and tied ResHead with Wave 59's six value channels and lexical-prefix query to match the requested state and parameter budgets. The Soft-KV arms have identical seeded initial parameters. All arms train with 3.0 times four-choice terminal answer CE and 2.5 times full-vocabulary next-token prose CE, with prose label smoothing 0.1. The auxiliary path decodes the normalized associative read output, using the shared norm and tied head. Its weight multiplies the corresponding weighted CE. The two decoupled arms set the auxiliary prose weight to zero. The full prose path stays active on all arms. The oracle alone receives lexical slot and address supervision. Soft-KV receives ordinary recall targets and prose tokens, with no separate admission, slot, entity, positional or role labels. All comparisons use the same update horizon. There is no dense recall language-model loss.

## Data and training protocol

Each 159-token recall sequence contains twelve nonoverlapping K:V. quartets, with eight distinct keys and four revisions. The eight latest values contain each of the four answers twice. The queried key and colon terminate the prompt. Filler and distractor values provide no query-position cue. The eligible lag range is 16–156, and all evaluation episodes are shared across arms within seed. Beyond-window recall pools lags 25–156. The curriculum changes the admissible layout cap only during primary-arm training. The first two intervals end at 25% and 55% of updates, with the final 45% at cap 156. The suggested cap of 40 cannot fit twelve length-four quartets with gaps of at least four and minimum lag 16. The geometric minimum is 60. Candidate schedules are (64, 88, 156) and (72, 104, 156).

The tokenizer is fit on eight base-commit prose documents, with 768 BPE merges above byte IDs and the stop token at 256. Reserved recall bytes stay single-token. The prose split uses Wave 56's document manifests. Development scores on one disjoint document. Held-out scores on two independent documents after overlapping paragraph exclusion. Recall evaluation uses 1,024 balanced episodes per cell. Adam uses learning rate 0.005, beta values 0.9 and 0.999, epsilon 1e-8 and disabled bias correction. Each update uses eight recall episodes and 12 prose windows of 24 next-token targets.

- Timing and objective calibration seeds (8886001, 8886012, 8886023).
- Untrained control seeds (8886101, 8886112, 8886123).
- Key-blind fit and test seeds (8886201, 8886212).
- Held-out seeds (9998001, 9998012, 9998023, 9998034, 9998045, 9998056, 9998067, 9998078).

Twelve coordinate-only readers, position-then-value readers, and full-context key-blind readers are fit and evaluated on disjoint draws. Their registered ceiling is 30%. A cutoff-aware key-blind reader is capped at 35% beyond window. The untrained control ceiling is 45% across registered recall metrics. Training-only BPE and disjoint prose are reverified during audit. Unigram and interpolated bigram prose baselines are recorded on the same scoring bytes.

## Development calibration

Mode prereg first probes all six arms on all three development seeds for 160 updates using auxiliary weight 1.0 and caps (64, 88, 156). Each per-arm projection averages the measured nontraining wall cost and training time scaled to the candidate horizon. The projection dispatches 48 cells in seed-major arm order to two workers, assigning each successive cell to the worker with the lowest projected load. Choose the largest multiple of 100 in [1,200, 1,800] with projected wall time at most 1,950 s. Abort before freeze if no horizon is eligible.

Search all six combinations of auxiliary weight {0.5, 1.0, 2.0} and the two candidate schedules on the three development seeds for 600 updates per cell. Select maximum mean beyond-window recall, with lower mean development prose BPB as the tie-breaker and grid order breaking exact ties. Apply the chosen weight to all three bottleneck arms. Record all timing and selection cells here before freeze. Held-out uses hardcoded constants verified against the frozen selection and never reads the calibration artifact.

## Held-out decision and contrasts

The primary passes only if its mean beyond-window recall is at least 0.65, at most two of eight seeds collapse, both paired recall gains are positive and Holm-adjusted p < 0.05, and both one-sided paired 90% prose BPB upper bounds are at most +0.05. A seed collapses exactly when beyond_window < 0.40. The comparators for both paired criteria are pure_gdn_untied and reshead_soft_kv_s16_baseline. The prose upper bound is mean paired difference plus t(0.90, 7) times its standard error. Each paired test uses eight seed differences (df = 7).

The recall family contains nine contrasts by eight endpoints, for 72 two-sided tests with Holm adjustment. Endpoints comprise four lag-band recalls, pooled beyond-window recall, Latest-4, Stale-4 and Latest-2. Prose BPB has its own nine-test family. The registered contrasts, in order, are full minus baseline, decoupled minus full, primary minus decoupled, primary minus full, primary minus baseline, primary minus pure GDN, baseline minus pure GDN, oracle minus primary, and oracle minus baseline. Full minus baseline measures the full memory auxiliary at the extended horizon and provides a Wave 59 replication comparison. Decoupled minus full isolates removal of auxiliary prose loss. Primary minus decoupled isolates the curriculum conditional on the recall-only loss. These are simple contrasts. The arm set lacks an independently crossed full-memory curriculum cell, and the historical 900-update runs use different seeds and objectives. A factorial interaction or isolated horizon effect cannot be estimated from these comparisons.

## Freeze and audit

The freeze is a clean direct child of the certified base adding only this preregistration, the model, runtime, runner and regression tests. One locked held-out execution uses a 2,400 s wall cap and two workers under nice -n 10. Controls and preregistration are bound to the lock. The journal retains raw integer recall counts, prose nats and byte counts for all cells, and a canonical run manifest. Successful output publication must complete before the deadline. A late publication removes the output and truncates and syncs the journal to its last cell boundary.

The report-only direct child pins both the journal and payload SHA-256. The default audit reads each artifact once, verifies the committed pins, reconstructs the canonical payload from the captured journal, and independently checks paired Student-t and Holm probabilities to 1e-12. Sequence tests mutate future tokens and require exactly 0.0 change in full and memory-only prefix logits in float32 and float64. The tests also compare the associative state and logits with streaming inference and exercise artifact modes under root and nobody umasks 0077 and 0022.

The WSL1 checkout is `/root/tmt-w60` and the evidence root is `/var/tmp/tmt-w60-decoupled-mem-bottleneck-curriculum-held-out`. Run the idle gate before each Python test, calibration or benchmark invocation. Run it from a shell script so its own command line does not match `pgrep`.

~~~bash
cd /root/tmt-w60
until ! pgrep -f 'pytest|run_w' >/dev/null; do sleep 15; done
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/root/tmt-venv-cpu/bin/python
runner=scripts/run_w60_decoupled_mem_bottleneck_curriculum.py
archive=/var/tmp/tmt-w60-decoupled-mem-bottleneck-curriculum
~~~

Under that environment, use `nice -n 10 "$python" "$runner" --mode prereg --workers 2 --out "$archive/calibration.json"` and `nice -n 10 "$python" "$runner" --mode controls --workers 2 --out "$archive/controls.json"` before freeze. Run the targeted and full pytest suites with `-q -p no:cacheprovider`. After checking out the clean freeze, use `nice -n 10 "$python" "$runner" --mode held-out --workers 2 --freeze "$(git rev-parse HEAD)"` once. After adding the report-only child, run `"$python" "$runner" --mode audit`.

The nobody tests use the same checkout and interpreter through bind mounts in a private mount namespace. The temporary `/root` inside that namespace exposes only those two paths. The host `/root` retains mode 0700.

## Development evidence

Controls LF SHA-256 `0d94762c6e40d2bc7fe7c9642d56d75fe29448044893e9f0d69626dc60583349`
Calibration LF SHA-256 `edb34ae202d05529a8dfa996110e745cbcbe7904d36f610b9191b24f29a29925`
Frozen selection `{"updates":1200,"weights":[1.0],"curriculum":[64,88,156],"projection":1850.6236889664581}`

Calibration used two workers. All 36 cells completed in 490.619 s. The selected 600-update configuration averaged 25.21% beyond-window recall and 3.45442 development prose BPB.

### Horizon projection

| Updates | Projected 48-cell wall seconds |
| ---: | ---: |
| 1200 | 1850.624 |
| 1300 | 1996.570 |
| 1400 | 2142.517 |
| 1500 | 2288.037 |
| 1600 | 2433.463 |
| 1700 | 2578.889 |
| 1800 | 2724.314 |

### Timing and calibration cells

| Phase | Seed | Arm | Weight | Candidate caps | Beyond-window hits / total | Prose BPB | Last loss | Training s | Cell wall s |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| timing | 8886001 | pure_gdn_untied | 1.0 | 64/88/156 | 230/901 | 3.689052 | 16.530048 | 7.400 | 9.530 |
| timing | 8886012 | pure_gdn_untied | 1.0 | 64/88/156 | 235/920 | 3.606451 | 15.933490 | 7.404 | 9.519 |
| timing | 8886023 | pure_gdn_untied | 1.0 | 64/88/156 | 223/920 | 3.629440 | 16.209772 | 7.393 | 9.478 |
| timing | 8886001 | reshead_soft_kv_s16_baseline | 1.0 | 64/88/156 | 232/901 | 3.606826 | 17.208534 | 9.744 | 14.697 |
| timing | 8886012 | reshead_soft_kv_s16_baseline | 1.0 | 64/88/156 | 231/920 | 3.526994 | 16.299845 | 10.953 | 16.015 |
| timing | 8886023 | reshead_soft_kv_s16_baseline | 1.0 | 64/88/156 | 229/920 | 3.580384 | 16.580580 | 9.652 | 14.589 |
| timing | 8886001 | reshead_soft_kv_s16_mem_full | 1.0 | 64/88/156 | 236/901 | 3.627064 | 36.840179 | 13.217 | 18.260 |
| timing | 8886012 | reshead_soft_kv_s16_mem_full | 1.0 | 64/88/156 | 234/920 | 3.528044 | 34.837013 | 13.324 | 18.167 |
| timing | 8886023 | reshead_soft_kv_s16_mem_full | 1.0 | 64/88/156 | 227/920 | 3.616842 | 35.577084 | 13.709 | 18.642 |
| timing | 8886001 | reshead_soft_kv_s16_mem_decoupled | 1.0 | 64/88/156 | 234/901 | 3.619723 | 21.850506 | 10.080 | 14.916 |
| timing | 8886012 | reshead_soft_kv_s16_mem_decoupled | 1.0 | 64/88/156 | 238/920 | 3.535157 | 20.687893 | 9.376 | 14.440 |
| timing | 8886023 | reshead_soft_kv_s16_mem_decoupled | 1.0 | 64/88/156 | 233/920 | 3.595683 | 20.690006 | 9.447 | 14.447 |
| timing | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 232/901 | 3.613079 | 21.374981 | 9.429 | 14.612 |
| timing | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 231/920 | 3.578620 | 20.661329 | 9.563 | 14.679 |
| timing | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 233/920 | 3.514899 | 20.343935 | 9.272 | 14.164 |
| timing | 8886001 | sup_inplace_s16_reshead | 1.0 | 64/88/156 | 901/901 | 3.695219 | 14.095321 | 8.105 | 11.923 |
| timing | 8886012 | sup_inplace_s16_reshead | 1.0 | 64/88/156 | 920/920 | 3.627295 | 12.618633 | 8.149 | 11.954 |
| timing | 8886023 | sup_inplace_s16_reshead | 1.0 | 64/88/156 | 920/920 | 3.606824 | 12.802379 | 8.120 | 10.929 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 64/88/156 | 223/901 | 3.525856 | 17.338577 | 35.817 | 41.344 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 64/88/156 | 222/920 | 3.586607 | 17.965172 | 35.823 | 40.571 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 64/88/156 | 234/920 | 3.575354 | 18.291815 | 36.010 | 41.147 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 72/104/156 | 224/901 | 3.436936 | 16.961187 | 36.015 | 41.089 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 72/104/156 | 229/920 | 3.511491 | 18.218370 | 35.082 | 40.281 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 0.5 | 72/104/156 | 236/920 | 3.390790 | 18.438717 | 35.100 | 40.287 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 224/901 | 3.413255 | 19.127522 | 35.327 | 40.073 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 236/920 | 3.521843 | 20.027466 | 35.358 | 40.591 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 64/88/156 | 231/920 | 3.428169 | 20.775249 | 35.098 | 40.021 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 72/104/156 | 224/901 | 3.460945 | 19.128017 | 35.048 | 40.081 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 72/104/156 | 230/920 | 3.550596 | 20.333220 | 35.293 | 40.200 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 1.0 | 72/104/156 | 233/920 | 3.467313 | 20.620605 | 35.113 | 40.277 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 64/88/156 | 226/901 | 3.457567 | 23.292727 | 35.126 | 39.979 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 64/88/156 | 226/920 | 3.531392 | 24.109049 | 35.110 | 40.046 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 64/88/156 | 219/920 | 3.454589 | 24.859095 | 34.989 | 39.914 |
| search | 8886001 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 72/104/156 | 222/901 | 3.470170 | 23.467182 | 34.965 | 39.918 |
| search | 8886012 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 72/104/156 | 228/920 | 3.504166 | 24.261169 | 35.476 | 40.785 |
| search | 8886023 | reshead_soft_kv_s16_mem_decoupled_curr | 2.0 | 72/104/156 | 237/920 | 3.530050 | 25.055252 | 35.421 | 40.533 |

| Weight | Caps | Mean 25â€“156 | Prose BPB |
| ---: | --- | ---: | ---: |
| 0.5 | 64/88/156 | 24.77% | 3.562606 |
| 0.5 | 72/104/156 | 25.13% | 3.446405 |
| 1.0 | 64/88/156 | 25.21% | 3.454422 |
| 1.0 | 72/104/156 | 25.06% | 3.492951 |
| 2.0 | 64/88/156 | 24.48% | 3.481183 |
| 2.0 | 72/104/156 | 25.06% | 3.501462 |

### Controls

Maximum untrained recall across the 18 cells was 32.05%. Key-blind beyond-window recall was 25.40% for position only, 24.86% for position then value, 24.86% for full context, and 27.77% for the cutoff-aware control.

~~~text
Published /var/tmp/tmt-w60-decoupled-mem-bottleneck-curriculum/controls.json with maximum untrained recall 32.05%
~~~

### Verification before freeze

Targeted pytest exit status 0.

~~~text
.....................................................                    [100%]
53 passed in 12.76s
~~~

Full repository pytest exit status 1.

~~~text
........................................................................ [  1%]
........................................................................ [  2%]
........................................................................ [  4%]
........................................................................ [  5%]
......................F................................................. [  7%]
........................................................................ [  8%]
........................................................................ [ 10%]
........................................................................ [ 11%]
........................................................................ [ 13%]
........................................................................ [ 14%]
........................................................................ [ 16%]
........................................................................ [ 17%]
........................................................................ [ 19%]
........................................................................ [ 20%]
........................................................................ [ 22%]
...................s.................................................... [ 23%]
........................................................................ [ 25%]
........................................................................ [ 26%]
........................................................................ [ 28%]
........................................................................ [ 29%]
........................................................................ [ 31%]
........................................................................ [ 32%]
........................................................................ [ 34%]
........................................................................ [ 35%]
........................................................................ [ 37%]
........................................................................ [ 38%]
........................................................................ [ 40%]
........................................................................ [ 41%]
........................................................................ [ 43%]
........................................................................ [ 44%]
........................................................................ [ 46%]
........................................................................ [ 47%]
........................................................................ [ 49%]
........................................................................ [ 50%]
........................................................................ [ 52%]
........................................................................ [ 53%]
........................................................................ [ 55%]
........................................................................ [ 56%]
........................................................................ [ 58%]
........................................................................ [ 59%]
........................................................................ [ 61%]
........................................................................ [ 62%]
........................................................................ [ 64%]
........................................................................ [ 65%]
........................................................................ [ 67%]
........................................................................ [ 68%]
........................................................................ [ 70%]
........................................................................ [ 71%]
........................................................................ [ 73%]
........................................................................ [ 74%]
........................................................................ [ 76%]
........................................................................ [ 77%]
........................................................................ [ 79%]
........................................................................ [ 80%]
........................................................................ [ 82%]
........................................................................ [ 83%]
........................................................................ [ 85%]
........................................................................ [ 86%]
........................................................................ [ 88%]
........................................................................ [ 89%]
........................................................................ [ 91%]
........................................................................ [ 92%]
........................................................................ [ 94%]
........................................................................ [ 95%]
........................................................................ [ 97%]
........................................................................ [ 98%]
.............................................................            [100%]
=================================== FAILURES ===================================
__________________________ test_optimizer_traces_once __________________________

monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x7f8c5e019e10>
model_init = <function model_init.<locals>.create at 0x7f8c591943b0>

    def test_optimizer_traces_once(monkeypatch, model_init):
        model: Model = model_init()
        optimizer = model.optimizer.opt

        calls = []
        original = optimizer.apply_gradients

        def counted(*args, **kwargs):
            calls.append(None)
            return original(*args, **kwargs)

        monkeypatch.setattr(optimizer, 'apply_gradients', counted)

        model.reset()
        for i in range(20): model.train_step((65 + i, 66 + i, False))

        assert int(optimizer.state['step'].item()) == 20
>       assert len(calls) <= 2
E       assert 20 <= 2
E        +  where 20 = len([None, None, None, None, None, None, ...])

test/model/test_model.py:112: AssertionError
=============================== warnings summary ===============================
test/runtime/test_w40_ppr_ood.py::test_report_formats_infinite_t_statistic
  /root/tmt-w60/scripts/run_w40_report.py:20: PendingDeprecationWarning: FileType is deprecated. Simply open files after parsing arguments.
    parser.add_argument('artifact', type=argparse.FileType('r', encoding='utf-8'))

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed, 4811 passed, 1 skipped, 1 warning in 1068.94s (0:17:48)
~~~

The optimizer trace assertion was also checked on the clean certified base. Exit status 1.

~~~text
F                                                                        [100%]
=================================== FAILURES ===================================
__________________________ test_optimizer_traces_once __________________________

monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x7f418b3329e0>
model_init = <function model_init.<locals>.create at 0x7f41890a8ca0>

    def test_optimizer_traces_once(monkeypatch, model_init):
        model: Model = model_init()
        optimizer = model.optimizer.opt

        calls = []
        original = optimizer.apply_gradients

        def counted(*args, **kwargs):
            calls.append(None)
            return original(*args, **kwargs)

        monkeypatch.setattr(optimizer, 'apply_gradients', counted)

        model.reset()
        for i in range(20): model.train_step((65 + i, 66 + i, False))

        assert int(optimizer.state['step'].item()) == 20
>       assert len(calls) <= 2
E       assert 20 <= 2
E        +  where 20 = len([None, None, None, None, None, None, ...])

test/model/test_model.py:112: AssertionError
=========================== short test summary info ============================
FAILED test/model/test_model.py::test_optimizer_traces_once - assert 20 <= 2
1 failed in 0.20s
~~~
