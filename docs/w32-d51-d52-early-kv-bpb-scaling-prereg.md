# Wave 32 Partner (`D#51 x D#52`) Pre-Registration: Closing the Prose BPB Penalty in Zero-Cross-Stage-Gradient `early_stage_kv` `K = 4` Pipelines (`n = 8`, `df = 7`)

Request `R-W32-NEON-D51-D52-EARLY-KV-BPB-SCALING`. Built on `origin/feat/w31-d51-d52-early-stage-kv-pipeline` @ `4fc2db8410a030c1df2334a665d88a8d45a52b2a` (the cutoff `HEAD` for this pre-registration). Every Wave 32 file is strictly additive; **0 bytes diff** on all Wave 26-31 files (`git diff --binary 4fc2db8..HEAD` touches only the four Wave 32 freeze files plus the later report). Wave 32 code lives only in:

- `src/tmt/runtime/w32_early_kv_bpb_scaling.py`
- `scripts/run_w32_early_kv_bpb_scaling.py`
- `test/runtime/test_w32_early_kv_bpb_scaling.py`
- `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` (this file)

This pre-registration is committed inside the freeze commit **before** any held-out seed is executed.

## Motivation & Research Question

Wave 31 (`4fc2db84`) showed that `early_stage_kv::local_ce_k4_1124_tau1` (Stage-0 `SalienceKVSWABlock`, exact `0.0` cross-stage backward gradient, `0.0%` simulated sync bubble, `301.5 KB` peak stage memory) recovers beyond-window recall under decoupling (`82.50 +- 23.86%`, `+54.17 pp` vs rear, `p_holm = 0.03571`) but pays a prose BPB penalty (`1.177 +- 0.169` vs `0.700` E2E, `+0.4776`, `p_holm = 0.04646`). `h0_fwd_k4_1124_tau1` (`alpha = 0.5`) trimmed BPB by `-0.0685` while keeping `82.40%` recall.

**Question:** at matched parameters (`<= 2.00%` backbone spread) and with exact `0.0` cross-stage gradients on `100%` of training steps, can pairing `[salience_kv, tmt0]` inside Stage 0 (before the first stop-gradient cut), with or without RMSNorm-scaled detached Stage-0 rear residual forwarding, close the prose BPB penalty without giving up beyond-window recall? `n = 8` (`df = 7`) is used to pin down both effects.

## Architectures & Parameter Parity (`<= 2.00%`)

Both backbones are 8-layer multiscale recurrent-attention hybrids (`spread = 96`, `swa_window = 24`, `swa_heads = 2`, `swa_head_dim = 8`, `kv_slots = 16`, `kv_mode = MODE_SALIENCE`):

| Backbone | Block stack | `dim` | Backbone trainable params | Delta vs min | KV bank state |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `7 x tmt0 + swa` | 32 | 28,305 | +0.00% | 0.00 KB |
| `early_stage_kv` | `salience_kv + 6 x tmt0 + swa` | 30 | 28,616 | +1.10% | 2.19 KB |

Backbone spread is **`1.10%`** (`<= 2.00%`, hard gate), checked against both `estimate_params` and instantiated trainable-parameter counts (unit test).

**Training-only `LocalCEHead` disclosure (not gated, disclosed up front).** Decoupled `K = 4` cells train three extra stage-local `LocalCEHead` modules (`LayerNorm + Linear(dim, 257)`) that are discarded at inference: `25,635` params for `dim = 32` and `24,081` for `dim = 30`. Total training parameters therefore range from `28,305` (E2E `tmt0x7+swa`) to `53,940` (decoupled `tmt0x7+swa`), a total-training spread of roughly `90%`. The `<= 2.00%` gate applies to the inference backbone, as in Waves 30-31; the head parameters are reported per cell in the report.

## Focused 7-Cell Matrix (`56` held-out cell-seeds across `n = 8`)

| Backbone | Regime | Partition | Objective | `tau` | Stage-0 rear residual |
| --- | --- | :---: | --- | ---: | --- |
| `tmt0x7+swa` | `e2e_k1` | `[8]` | E2E | 0 | none |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | LocalCE | 1 | none |
| `early_stage_kv` | `e2e_k1` | `[8]` | E2E | 0 | none |
| `early_stage_kv` | `local_ce_k4_1124_tau1` (W31 reference) | `[1,1,2,4]` | LocalCE | 1 | none |
| `early_stage_kv` | `pair_k4_2114_tau1` | `[2,1,1,4]` | LocalCE | 1 | none |
| `early_stage_kv` | `pair_lnh0_k4_2114_tau1` | `[2,1,1,4]` | LocalCE | 1 | `x + 0.5 * RMSNorm(sg(h0))` |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | LocalCE | 1 | `x + 0.5 * RMSNorm(sg(h0))` |

`pair_*` arms place `[salience_kv, tmt0]` together in Stage 0 so the key-addressable block and one `tmt0` layer share Stage 0's `LocalCEHead` before the first stop-gradient boundary. The RMSNorm is parameter-free and per-token (strictly causal; adds no parameters). Training budget is identical to Waves 30-31: `updates = 200`, `batch_mult = 2`, `lr = 8e-3` (linear decay from step `140`), `grad_clip = 2.0`, `train_span_min = 8`, `train_span_max = 84`, `curriculum_frac = 0.4`, `train_queries = 4`, `assoc_pairs = 4`, `context_loss_weight = 0.05`, `prose_train_sentences = 2`. Evaluation: 4-choice associative recall (`chance = 25.0%`) at `@16`, `@48`, `@80` (`96` balanced probes per span, "beyond-window" = mean of `@48/@80`) plus batched templated prose BPB (`8` docs x `3` sentences).

## Hard Invariants (gates, not hypotheses)

1. **Exact `0.0` cross-stage backward gradient on `100%` of decoupled training steps.** `verify_zero_cross_stage_gradient` runs at **every** training step of every decoupled cell-seed and raises on any non-zero upstream gradient. The report publishes `leak steps / checked steps` per cell (expected `0 / 1600` per decoupled cell over `8` seeds x `200` steps).
2. Exact `0.0` future-token causality (unit tests per cell, including the RMSNorm residual).
3. Backbone parameter spread `<= 2.00%`.
4. `0` bytes diff of the four freeze files between the freeze commit and the report commit; `0` bytes diff of all Wave 26-31 files.
5. Held-out cohort `HELDOUT_SEEDS = (33401, 33412, 33423, 33434, 33445, 33456, 33467, 33478)`, `cohort_sha = ` `HELDOUT_COHORT_SHA` (printed by the report), executed exactly once.

A failure of any gate voids the run and is reported as such.

## Cohort Freshness & Single-Attempt Discipline

- `HELDOUT_SEEDS` are disjoint from `DEV_SEEDS = (11, 22, 33)`, from every prior held-out cohort in `PRIOR_HELDOUT_SEEDS` (unit-tested, includes Wave 31 `33201..33245`), and are verified unused at cutoff `HEAD` `4fc2db84`: `git grep -w` of each seed over `HEAD` (excluding the three Wave 32 files) finds `0` hits. The only repository mentions are swarm dispatch/planning notes on `swarm/ops` that name this wave's cohort `33401..33478` before execution (an allocation, not a run), plus an unrelated p-value (`0.33423`) in a Wave 30 report. No benchmark has ever run on these seeds.
- **Canonical `O_EXCL` lock (outside the git tree):** `/var/tmp/tmt-w32-d51-d52-early-kv-bpb/held_out_w32_d51_d52_early_kv_bpb_scaling_<cohort_sha>.lock`. The CLI `held_out --lock` accepts only a path that resolves to this canonical path; anything else exits with code `2` **before** any benchmark work and without touching the lock or output paths (unit-tested). The lock is created with `O_CREAT | O_EXCL` and embeds `cohort_sha`.
- **Atomic publish:** the held-out JSON is serialized to a temp file in the target directory, `fsync`ed, then published with a no-overwrite `os.link`; a serialization failure or existing target leaves no target file and no temp residue (unit-tested). Output goes to `/var/tmp/tmt-w32-d51-d52-early-kv-bpb/`; `runs/` stays gitignored and untracked.

## Dev Calibration (`DEV_SEEDS = (11, 22, 33)` ONLY; `n = 3`, `df = 2`; never reused as evidence)

7 cells x 3 seeds = `21` runs, `227 s` wall at `--workers 3` on Host R WSL1 `Ubuntu`; re-run after the final code (per-step gradient check added) reproduced the first dev pass bit-for-bit in every reported mean/SD. `600 / 600` steps checked per decoupled cell, `0` leaks.

| Backbone | Regime | Beyond (@48/80) | Prose BPB | Peak stage mem (analytic) |
| --- | --- | ---: | ---: | ---: |
| `tmt0x7+swa` | `e2e_k1` | 28.65 +- 5.51% | 0.714 +- 0.055 | 477.0 KB |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | 31.25 +- 3.17% | 0.879 +- 0.017 | 318.0 KB |
| `early_stage_kv` | `e2e_k1` | 44.97 +- 11.44% | 0.684 +- 0.041 | 447.2 KB |
| `early_stage_kv` | `local_ce_k4_1124_tau1` | 63.02 +- 35.70% | 1.365 +- 0.272 | 298.1 KB |
| `early_stage_kv` | `pair_k4_2114_tau1` | 54.34 +- 23.96% | 0.923 +- 0.028 | 298.1 KB |
| `early_stage_kv` | `pair_lnh0_k4_2114_tau1` | 56.08 +- 27.19% | **0.857 +- 0.049** | 347.8 KB |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | 54.51 +- 26.46% | 0.904 +- 0.047 | 298.1 KB |

Dev reading (underpowered, `df = 2`, no dev contrast significant after Holm): all three pairing arms cut prose BPB by `0.44-0.51` versus the W31 reference with `0/3` seeds worse, at a point-estimate beyond-window recall cost of `-6.9` to `-8.7 pp` with CIs spanning `+-30 pp`. The RMSNorm residual helped BPB on `[2,1,1,4]` (`-0.066`, `0/3`), and moving to the balanced `[2,1,2,3]` partition restored the `298.1 KB` memory ceiling at `+0.047` BPB. Dev recall is far below W31's held-out `82.50%`; the per-seed dev spread is bimodal (seed `33` fails to bind for every decoupled arm), which is exactly why `n = 8` is being used.

No arm was dropped or added after seeing dev results; the three `pair_*` arms and the stabilization mechanisms were fixed before dev, and dev only confirmed the code runs and the invariants hold.

## Primary Clauses (confirmatory)

All tests are two-sided paired `t` tests over seeds (`df = 7`) with standard `95%` paired CIs (`t_{0.975,7} = 2.365`).

- **P1 (BPB stabilization, Family A, `prose_bpb`):** each `pair_*` arm has lower prose BPB than `early_stage_kv::local_ce_k4_1124_tau1`. Hypothesis direction: negative delta. Headline arm for reporting: `pair_lnh0_k4_2114_tau1` (best dev BPB); the other two are reported with equal prominence.
- **P2 (recall retention, Family A, `recall_beyond`):** the same contrasts on beyond-window recall. We pre-declare a *retention* reading only if the lower `95%` CI bound of the delta exceeds `-15 pp`; otherwise recall change is reported as inconclusive or a tradeoff, whichever the point estimate and CI support. This `-15 pp` margin is a reporting convention and is not a Holm-gated test.
- **P3 (remaining gap to E2E, Family B):** `prose_bpb` and recall of each decoupled `early_stage_kv` arm minus `early_stage_kv::e2e_k1`. Descriptive of how much of the BPB penalty remains.
- **P4 (vs SWA baselines, Family C):** `early_stage_kv` arms vs `tmt0x7+swa::local_ce_k4_1124_tau1` (and E2E-vs-E2E and W31-vs-SWA reference contrasts).
- **Secondary (descriptive, no confirmatory claim):** `recall_span16/48/80`, bank hit rates, analytic peak stage memory, `sim_sync_bubble`, `sim_speedup`, `peak_rss_mb`, `train_tokens_per_sec`.

## Multiplicity Plan

Holm-Bonferroni is applied **per metric within each contrast family** (the Wave 30-31 convention): Family A `m = 5`, Family B `m = 4`, Family C `m = 5` contrasts per metric over `5` metrics (`recall_span16/48/80`, `recall_beyond`, `prose_bpb`); family sizes are enforced by `EXPECTED_FAMILY_SIZES` and unit tests. The report also publishes a **pooled-Holm sensitivity column** (`p_holm (pooled)`) that adjusts across all `5 x m` tests in a family (Family A: `25`, Family B: `20`, Family C: `25`). The per-metric Holm column is the confirmatory one; **any claim that holds only under per-metric Holm and not under pooled Holm will be labelled as such**, and `recall_span16/48/80` rows are descriptive. There is no `holm_ci` (non-simultaneous CIs are the plain paired `95%` CIs). With `n = 8`, single-contrast p-values are exact `t(7)` tails.

## Explicit Metric Scope

- **Trainer lag (`trainer_lag_impl = 'lagged_weight_recomputation'`):** the single-process CPU trainer emulates `tau = 1` by snapshotting `theta_{t-1}` and recomputing the upstream forward pass on the current batch. Single-process CPU `train_tokens_per_sec` includes that extra forward pass and is **not** a multi-device throughput measurement; it is also affected by the per-step gradient verification added in Wave 32 (on all decoupled cells equally).
- **Analytic discrete-event DAG (`sim_schedule_kind = 'analytic_discrete_event_dag'`):** `sim_sync_bubble_c0/c4`, `sim_speedup_vs_tau0_c0/c4` are deterministic analytic schedule models with `tau = 1` cached boundary ring buffers, never multi-GPU wall-clock.
- **Analytic stage memory (`stage_mem_kind = 'analytic_full_inventory'`):** deterministic `(B, T, D)` fp32 activation-tensor ceilings; vocab-wide logits `(B, T, V)` excluded consistently. The RMSNorm residual arm on `[2,1,1,4]` retains the detached Stage-0 output through the rear stage, which is why its analytic ceiling is `347.8 KB` instead of `298.1 KB`.
- **`peak_rss_mb` (`ru_maxrss`):** measured process memory, reported separately; with `--workers 3` spawn workers it reflects each worker process, not a single-model footprint.
- **Single host:** all results are from one machine (Host R WSL1 `Ubuntu`, CPU MLX). No cross-host or GPU replication is claimed.

## Execution Protocol

1. Full pytest on Host R WSL1 `Ubuntu` (gated compiler wrapper + `/var/tmp` MLX cache), `>= 734 passed, 0 failed, 0 skipped`, **before** the freeze commit.
2. Freeze commit (`src/`, `test/`, `scripts/`, this file) authored as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
3. One held-out run: `python scripts/run_w32_early_kv_bpb_scaling.py held_out /var/tmp/tmt-w32-d51-d52-early-kv-bpb/held_out_w32_d51_d52_early_kv_bpb_scaling.json --workers 3` under `nice -n 10`.
4. `git diff --binary <freeze>..HEAD -- src/ test/ scripts/ docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` is `0` bytes; report written with LF SHA-256 digests of the four freeze files; full pytest re-run after the report; push only to `origin`.
5. Honest disclosure: negative and tradeoff results (for example BPB falling while recall also falls) are reported as such. A rerun after a failure is not permitted on this cohort; a failed or voided run is documented, not retried.
