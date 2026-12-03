# Wave 33 Partner (`D#51 x D#52`) Pre-Registration: Stabilizing Bimodal Early-Stage `SalienceKV` Recall in Zero-Cross-Stage-Gradient `K = 4` Pipelines (`n = 8`, `df = 7`)

Follow-up to `origin/feat/w32-d51-d52-early-kv-bpb-scaling` @ `f01d8a2ba7c0edd9189402fdf032790b3b6b47d9` (the cutoff `HEAD` for this pre-registration). Every Wave 33 file is strictly additive; **0 bytes diff** on every Wave 26-32 file. Wave 33 code lives only in:

- `src/tmt/runtime/w33_early_kv_stability.py`
- `scripts/run_w33_early_kv_stability.py`
- `test/runtime/test_w33_early_kv_stability.py`
- `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` (this file)
- `docs/w33-d51-d52-early-kv-bimodal-stability.md` (the report, written **after** the held-out run)

This pre-registration is committed inside the freeze commit **before** any held-out seed is executed.

## Motivation & Open Problems from Wave 32

Wave 32 (`f01d8a2`) cut about `68%` of the `early_stage_kv` prose-BPB penalty (`1.150 -> 0.836`) with `[salience_kv, tmt0]` Stage-0 pairing plus an RMSNorm-scaled detached rear residual, with exact `0.0` cross-stage gradients. It left two open problems:

1. **Bimodal seed-to-seed recall.** Beyond-window recall of `local_ce_k4_1124_tau1` was `43.62 +- 22.34%` (`25.5%..100%` across seeds), and the pairing arms `~56-58%` with SD `22-30 pp` and CIs spanning zero. Stage-0 `SalienceKV` binds on some random initializations and not on others.
2. **A `+0.148` BPB gap above `early_stage_kv::e2e_k1`** (`0.836` vs `0.689`, `p_holm = 0.03586`).

Wave 33 addresses problem 1 directly (the mechanism is diagnosed on dev seeds below) and reports problem 2 honestly as a secondary, descriptive outcome: none of the three interventions targets the BPB gap, and no BPB gain is claimed in advance.

## Dev Diagnosis of the Failure Mode (`DEV_SEEDS = (11, 22, 33)` ONLY)

Task layout: `k1 v1;k2 v2;...<filler>?kq` with keys `a..h`, values the digits `1..4`, filler letters. The queried value token sits `span` tokens before the answer position, so at `@48/@80` the value token is outside the `W = 24` local window and can only be read from the `M = 16` salience bank.

`SalienceKVSWABlock` selects the bank by a **hard top-`M` of `stop_gradient(salience)`** (`salience_selection(mx.stop_gradient(score), ...)`), and the scorer receives gradient only through the additive attention term `mem_bias + log_sigmoid(gate)` of tokens that are *already selected*. Diagnosing the Wave 32 best arm `pair_lnh0_k4_2123_tau1` on the three dev seeds (training, then reading the Stage-0 scorer on the eval probes at `@48`):

| Dev seed | Beyond recall | Bank hit @48 | Value digit in top-16 at init | Digit salience (final) vs non-digit (final) |
| ---: | ---: | ---: | ---: | ---: |
| `11` | `57.8%` | `100%` | `29.2%` | `+2.59` vs `-4.21` |
| `22` | `79.2%` | `100%` | `52.1%` | `+4.53` vs `-2.17` |
| `33` | `26.6%` | `46%` | **`92.7%`** | **`-2.16` vs `-1.48`** |

On the failing seed the scorer starts out *good* (the queried digit is in the bank for `92.7%` of probes) and training drives digit salience **below** non-digit salience (a sign collapse): before the retrieval path (`q/k/v/out`) is useful, the gate term and the prose LM rows, which never need the bank, push selected scores down, and a token that falls out of the bank can never be pushed back up because it is no longer selected. Seeds whose initial scorer misses the digits (seed `11`: `29.2%`) are never explored at all. The failure is therefore a **Stage-0 optimization instability of the gate, not a capacity limit**, and it is exactly the kind of failure the zero-cross-stage-gradient constraint cannot repair from downstream.

## Interventions (all strictly Stage-0-internal; exact `0.0` cross-stage gradient preserved)

Each intervention changes only how Stage 0 trains on its **own** `LocalCEHead` loss. The final-stage loss, the Stage `1..3` losses, the stale boundary recomputation, the detached rear residual and inference are untouched, so the cross-stage invariant holds by construction and is nevertheless **verified at every training step of every decoupled cell-seed** (`verify_zero_cross_stage_gradient`, raises on any non-zero upstream gradient).

| Arm | Partition | Rear residual | Stage-0 gate warm-up (`gate_warm_frac`) | Exploration noise (`explore_noise` -> `0` over `explore_anneal_frac`) |
| --- | :---: | --- | ---: | ---: |
| `pair_lnh0_k4_2123_tau1` (W32 best == **reference**) | `[2,1,2,3]` | `x + 0.5 * RMSNorm(sg(h0))` | `0` | `0` |
| `warm_k4_2123_tau1` (**headline**) | `[2,1,2,3]` | same | `0.25` (first `50` of `200` updates) | `0` |
| `warm50_k4_2123_tau1` | `[2,1,2,3]` | same | `0.50` (first `100` updates) | `0` |
| `warm_explore_k4_2123_tau1` | `[2,1,2,3]` | same | `0.25` | `2.0` annealed linearly to `0` over the first `50%` (`100`) updates |

- **Gate warm-up.** While warming, the gate in `mem_bias + log_sigmoid(gate)` is `stop_gradient`-ed, so `q/k/v/out/mem_bias` train on a bank whose scorer cannot yet be dragged negative; at the end of warm-up the gate is released. Selection itself is unchanged.
- **Exploration.** Training-only Gumbel noise (`mx.random.gumbel`, deterministic per `(seed, step)` key, never touching the global RNG) is added to the stop-gradient *selection* score so tokens outside the current top-`M` can be selected and receive gate gradient. Evaluation is noise-free.
- Both are implemented in `salience_kv_forward`, a copy of `tmt.model.salience_kv.batched_forward` that is **bit-identical** to the original when both controls are off (unit-tested), and the whole trainer with every intervention off reproduces the Wave 32 trainer **bit-for-bit** (unit-tested: identical `final_loss`, BPB, recall and bank hit).
- **Parameter parity.** No intervention adds an inference parameter: the backbone spread is the Wave 32 `1.10%` (`28,305` vs `28,616`; hard gate `<= 2.00%`). **Training-only `LocalCEHead` modules** (three upstream heads: `25,635` params at `dim = 32`, `24,081` at `dim = 30`) are discarded at inference and are *not* inside the gate; the total training-parameter spread across cells is `~88-90%` and is reported per cell. Decoupled-vs-E2E contrasts compare a decoupled run with extra training-only capacity against an E2E run without it.

### Screened and rejected on dev (kept in `ARM_SPECS` for provenance; **refused by held-out mode**, unit-tested)

- **Stage-0 associative-row loss up-weighting** (`boost_k4_2123_tau1`: constant `4x`; `boostsched_k4_2123_tau1`: `3x` decaying to `1x`) and its combinations with the other controls. Dev beyond-recall means were `0.30-0.46` (below the reference `0.545`) and BPB rose to `1.0-1.7` (reference `0.904`): Stage 0 over-fits the recall rows and starves the prose rows that the rear stages consume.
- **Exploration noise alone** (`explore_k4_2123_tau1`): `0.510` mean beyond recall and `0.926` BPB, no better than the reference. `warm_lowexp_k4_2123_tau1` (`warm 0.25` + noise `1.0` over `25%`) and `all3`/pairwise combinations were not better than `warm` either.

**Selection disclosure.** The three frozen interventions were chosen *after* two dev screening rounds (`12` arm configurations over `DEV_SEEDS` - the reference plus `11` candidates - `n = 3`, `df = 2`). The held-out cohort below has never been run. `warm` is the headline arm because it was the best dev arm (`0.670` mean beyond recall, no collapsed seed, BPB `0.915` vs the reference `0.904`); `warm50` is a dose check of the same mechanism; `warm_explore` tests whether exploration adds to the warm-up. Dev selection is not evidence and carries optimism: the held-out contrasts below are the only confirmatory results.

## Focused 6-Cell Matrix (`48` held-out cell-seeds across `n = 8`)

| Backbone | Regime | Partition | Objective |
| --- | --- | :---: | --- |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | LocalCE `tau = 1` (decoupled SWA baseline for BPB parity) |
| `early_stage_kv` | `e2e_k1` | `[8]` | E2E |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | LocalCE + RMSNorm rear residual (**W32 reference**) |
| `early_stage_kv` | `warm_k4_2123_tau1` | `[2,1,2,3]` | same + gate warm-up `0.25` |
| `early_stage_kv` | `warm50_k4_2123_tau1` | `[2,1,2,3]` | same + gate warm-up `0.50` |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | `[2,1,2,3]` | same + warm `0.25` + annealed exploration |

Training budget and evaluation are identical to Waves 30-32: `updates = 200`, `batch_mult = 2`, `lr = 8e-3` (linear decay from step `140`), `grad_clip = 2.0`, `train_span_min = 8`, `train_span_max = 84`, `curriculum_frac = 0.4`, `train_queries = 4`, `assoc_pairs = 4`, `context_loss_weight = 0.05`, `prose_train_sentences = 2`; 4-choice associative recall (`chance = 25.0%`) at `@16/@48/@80` (`96` balanced probes per span, "beyond-window" = mean of `@48/@80`) and batched templated prose BPB (`8` docs x `3` sentences).

## Hard Invariants (gates, not hypotheses)

1. **Exact `0.0` cross-stage backward gradient on `100%` of decoupled training steps**, checked at every step; the report publishes `leak steps / checked steps` per cell (expected `0 / 1600` per decoupled cell over `8` seeds x `200` steps).
2. Exact `0.0` future-token causality for every focused arm (unit tests, including the Stage-0 training controls).
3. Inference-backbone parameter spread `<= 2.00%`.
4. `0` bytes diff of the four freeze files between the freeze commit and the report commit; `0` bytes diff of all Wave 26-32 files; `0` tracked `runs/`; `0` tracked `swarm/` changes; `0` `.local` author emails.
5. Held-out cohort `HELDOUT_SEEDS = (41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278)`, executed exactly once.

A failure of any gate voids the run and is reported as such.

## Cohort Freshness & Single-Attempt Discipline

- `HELDOUT_SEEDS` are disjoint from `DEV_SEEDS = (11, 22, 33)` and from every prior held-out cohort in `PRIOR_HELDOUT_SEEDS` (unit-tested; includes the Wave 32 cohort `33401..33478` and the Wave 31 cohort `33201..33245`), and are verified unused: `git grep -w` of each of the eight seeds over cutoff `HEAD` (excluding the three Wave 33 code files) finds `0` hits, and `git log --all -S<seed>` hits (`0-4` commits per seed) are all digit-substring coincidences inside unrelated floating-point results (a whole-word `git grep -w` of those commits finds `0` hits). No benchmark has ever run on these seeds.
- **Canonical `O_EXCL` lock (outside the git tree):** `/var/tmp/tmt-w33-d51-d52-early-kv-stab/held_out_w33_d51_d52_early_kv_stability_<cohort_sha>.lock`. `held_out --lock` accepts only a path that resolves to this canonical path; anything else, **including a cyclic symlink (`RuntimeError`/`OSError`) or an embedded NUL**, exits `2` **before** any benchmark work, without a traceback, and without touching the lock or output paths (unit-tested). The lock is created with `O_CREAT | O_EXCL` and embeds `cohort_sha`.
- **Atomic publish:** the held-out JSON is serialized to a temp file in the target directory, `fsync`ed, then published with a no-overwrite `os.link`; a serialization failure or existing target leaves no target file and no temp residue (unit-tested). Output goes to `/var/tmp/tmt-w33-d51-d52-early-kv-stab/`; `runs/` stays untracked.

## Dev Calibration (`DEV_SEEDS = (11, 22, 33)` ONLY; `n = 3`, `df = 2`; never reused as evidence)

Final code, frozen 6-cell matrix, `18` runs, `224.8 s` wall at `--workers 3` on Host R WSL1 `Ubuntu`; `600 / 600` steps checked per decoupled cell, `0` leaks.

| Backbone | Regime | Beyond (@48/80) | Prose BPB | Bank hit @48/80 | Collapsed (`<= 30%`) / bound (`>= 90%`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `31.25 +- 3.17%` | `0.879 +- 0.017` | n/a | `1/3` / `0/3` |
| `early_stage_kv` | `e2e_k1` | `44.97 +- 11.44%` | `0.684 +- 0.041` | `85.8% / 67.0%` | `0/3` / `0/3` |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` (reference) | `54.51 +- 26.46%` | `0.904 +- 0.047` | `81.9% / 64.2%` | `1/3` / `0/3` |
| `early_stage_kv` | `warm_k4_2123_tau1` | `67.01 +- 17.56%` | `0.915 +- 0.069` | `91.0% / 82.3%` | `0/3` / `0/3` |
| `early_stage_kv` | `warm50_k4_2123_tau1` | `64.58 +- 16.26%` | `0.901 +- 0.120` | `89.2% / 82.6%` | `0/3` / `0/3` |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | `56.94 +- 27.74%` | `0.901 +- 0.025` | `87.5% / 65.6%` | `0/3` / `0/3` |

Dev reading (underpowered, selected on the same seeds): the gate warm-up lifted the failing seed `33` from `26.6%` to `48.4%` (`46.4%` at `warm50`, `50.0%` with exploration) and raised the `@48/80` bank hit rate, while prose BPB stayed at `0.90-0.92`. No arm reached the `>= 90%` bound on any dev seed, and no dev arm closes the BPB gap to `early_stage_kv::e2e_k1` (`0.684`). The effect on the *mean* is `+2 to +13 pp` (largest for `warm`) with per-arm SD `16-28 pp`, which is well below what `n = 8` can confirm.

## Primary Clauses (confirmatory)

All tests are two-sided paired `t` tests over seeds (`df = 7`) with standard `95%` paired CIs (`t_{0.975,7} = 2.365`).

- **P1 (stabilization, Family A, `recall_beyond`):** each warm-up arm vs the Wave 32 reference `pair_lnh0_k4_2123_tau1`. Pre-declared direction: positive delta. Headline arm: `warm_k4_2123_tau1`; the other two are reported with equal prominence.
- **P2 (reliability, descriptive per cell):** the number of seeds with beyond-window recall `>= 90%` ("bound") and `<= 30%` ("collapsed") out of `8`, and the per-arm SD. The Wave 32 pairing arms had SD `22-30 pp`; a *stabilization* claim requires both a lower collapse count than the reference **and** a lower SD, and is stated as such (and as "not demonstrated" if either fails). These counts are not Holm-gated.
- **P3 (BPB non-regression, Family A, `prose_bpb`):** each arm vs the reference. Non-inferiority reading only if the upper `95%` CI bound of the delta is `< +0.10` BPB (a reporting convention, not a Holm-gated test); otherwise the BPB change is reported as inconclusive or a tradeoff.
- **P4 (remaining BPB gap to E2E, Family B):** `prose_bpb` and recall of each decoupled arm minus `early_stage_kv::e2e_k1`. Descriptive; **no BPB-gap-closure claim is pre-registered**, and the report will state plainly that the `~+0.15` gap is expected to remain.
- **P5 (vs SWA baseline, Family C):** `early_stage_kv` decoupled arms vs `tmt0x7+swa::local_ce_k4_1124_tau1`.
- **Secondary (descriptive, no confirmatory claim):** `recall_span16/48/80`, bank hit rates, the Stage-0 salience gap (digit minus non-digit salience at `@48`), analytic peak stage memory, `sim_sync_bubble`, `sim_speedup`, `peak_rss_mb`, `train_tokens_per_sec`.

## Multiplicity Plan

Holm-Bonferroni is applied **per metric within each contrast family** (the Wave 30-32 convention): Family A `m = 3`, Family B `m = 4`, Family C `m = 4` contrasts per metric over `5` metrics (`recall_span16/48/80`, `recall_beyond`, `prose_bpb`); family sizes are enforced by `EXPECTED_FAMILY_SIZES` and unit tests. The report publishes **both** the per-metric Holm p-value **and** a **pooled-family Holm** (`p_holm (pooled)`) that adjusts across all `5 x m` tests in a family (Family A: `15`, Family B: `20`, Family C: `20`). The per-metric Holm column is the confirmatory one; **any claim that holds only under per-metric Holm and not under pooled Holm will be labelled as such**, and the `recall_span16/48/80` rows are descriptive. There is no `holm_ci` (non-simultaneous CIs are the plain paired `95%` CIs). With `n = 8`, single-contrast p-values are exact `t(7)` tails.

## Explicit Metric Scope

- **Trainer lag (`trainer_lag_impl = 'lagged_weight_recomputation'`):** the single-process CPU trainer emulates `tau = 1` by snapshotting `theta_{t-1}` and recomputing the upstream forward on the current batch. `train_tokens_per_sec` includes that extra forward pass and the per-step gradient verification; it is **not** a multi-device throughput measurement.
- **Analytic discrete-event DAG (`sim_schedule_kind = 'analytic_discrete_event_dag'`):** `sim_sync_bubble_c0/c4`, `sim_speedup_vs_tau0_c0/c4` are deterministic analytic schedule models with `tau = 1` cached boundary ring buffers, never multi-GPU wall-clock. The interventions are training-time controls and change none of them.
- **Analytic stage memory (`stage_mem_kind = 'analytic_full_inventory'`):** `(B, T, D)` fp32 ceilings, vocab logits excluded; unchanged from Wave 32 (`298.1 KB` for the `[2,1,2,3]` arms vs `447.2 KB` E2E at dev shapes).
- **Gate warm-up and exploration are training-time-only.** They add no inference parameters and no inference compute; the evaluated model is the same `SalienceKVSWABlock` architecture as Wave 32.
- **`peak_rss_mb` (`ru_maxrss`):** measured process memory, reported separately; with `--workers 3` spawn workers it is per worker process.
- **Single host, `n = 8`.** One CPU MLX host (Host R WSL1 `Ubuntu`). Per-arm recall SD of `16-30 pp` means only effects of roughly `>= 20-25 pp` in the paired contrast are detectable at `df = 7`; a non-significant stabilization contrast is *not* evidence of no effect. No GPU or cross-host replication is claimed.

## Execution Protocol

1. Full pytest on Host R WSL1 `Ubuntu` with the exact command `wsl -d Ubuntu --cd "$PWD" -- bash -lc 'env -i PATH=/var/tmp/tmt-gated-gxx-74c392b3/bin:/usr/bin:/bin HOME=/root TMPDIR=/var/tmp MLX_CPU_CACHE_DIR=/var/tmp/tmt-mlx-cache PYTHONPATH="$PWD/src" /root/tmt-venv-cpu/bin/pytest -q -p no:cacheprovider'`, `> 754 passed, 0 failed, 0 skipped`, **before** the freeze commit and again **after** the report.
2. Freeze commit (`src/`, `test/`, `scripts/`, this file) authored as `Mehdi-Badawi <313264730+Mehdi-Badawi@users.noreply.github.com>`.
3. One held-out run: `nice -n 10 python scripts/run_w33_early_kv_stability.py held_out /var/tmp/tmt-w33-d51-d52-early-kv-stab/held_out_w33_d51_d52_early_kv_stability.json --workers 3`.
4. `git diff --binary <freeze>..HEAD -- src/ test/ scripts/ docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` is `0` bytes; the report is written with LF SHA-256 digests of the four freeze files; push only `HEAD:feat/w33-d51-d52-early-kv-bimodal-stability` to `origin`, never to `upstream`.
5. Honest disclosure: negative, null and tradeoff results (for example no change in collapse count, or a BPB regression) are reported as such. A rerun after a failure is not permitted on this cohort; a failed or voided run is documented, not retried.
