> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w30-d51-d52-salience-kv-pipeline-recall` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `cf7cbb501b45cdc4bebe36128eb85361a62a848b` *(docs-only remediation over freeze `bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085`, base `origin/mehdi/research-showcase` @ `35c8e37e84f9339961542de6dbbe96ca80f8270f`; `git diff --binary bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085..HEAD -- src/ test/ scripts/ docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md` is `0` bytes; prior Wave 26–29 frozen files untouched; `0` `.local` emails; `0` tracked `runs/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, Codex `10/10`)** (`VPS-REAUDIT-CODEX-W30-D51-D52-PIPELINE-RECALL`, `codex/gpt-6.2-sol` ultrafast, **`735 passed, 0 failed, 0 skipped in 430.94s`** VPS Linux CPU `/dev/shm`; `M1`/`M2`/`L1`/`L2` closed; `192/192` Markdown table rows match; LF SHA-256 `670f1978a3547bff31ef198c1878d7eac61ac32351fa7a10307006628920137d` verified before Post-Audit Disclosure Note; Neon author `735 passed in 720.09s` Host R WSL1 `Ubuntu`)

# PR Title: `D#51 × D#52`: Rear `SalienceKVSWABlock` (`W = 24, M = 16`) & Stop-Gradient Boundary Alignment in Decoupled Async Pipelines

## Summary & Held-Out Results (`(28401, 28412, 28423, 28434, 28445)`, `n = 5`, `df = 4`, `wall = 952.8 s`, `--workers 3`, `nice -n 10`, chance = `25.0%`)
Standalone Wave 30 module (`src/tmt/runtime/w30_salience_kv_pipeline.py`, `scripts/run_w30_salience_kv_pipeline.py`, `test/runtime/test_w30_salience_kv_pipeline.py`, `22` new Wave 30 tests) evaluating whether placing `SalienceKVSWABlock` (`W = 24, M = 16`, `2.19 KB` KV bank state) in the rear stage of decoupled `tau = 1` async pipelines (`K = 2 [3,5]` and `K = 4 [1,1,2,4]`), with exact stop-gradient cross-stage boundaries and optional lightweight stop-gradient boundary hidden feature alignment (`norm_mse`, `next_stage`, `w = 0.10`), preserves associative recall alongside `tau = 1` simulated bubble elimination:

- **Parameter Parity (`<= 2.00%` Gate Passed):** `tmt0x7+swa` (`dim = 32`, `28,305` params) vs `tmt0x6+swa_rear_salience_kv` (`dim = 30`, `28,616` params, **`+1.10%` spread**, `+2.19 KB` KV bank state).
- **Decisive Positive Under End-to-End (`e2e_k1`):**
  - **Beyond-window recall (`@48/@80`):** **`38.96 ± 4.22%`** vs `24.69 ± 1.20%` (**`+14.27 pp`**, `95% Paired CI [+9.29, +19.25]`, `t_4 = +7.96`, `p_raw = 0.00135`, **`p_holm = 0.00676`** per-metric / **`p ≈ 0.0338`** pooled-metric family sensitivity, **`5/0/0`** wins).
  - **Recall `@80` & `@48`:** `@80` reaches **`41.25 ± 6.28%`** vs `23.54 ± 2.51%` (`+17.71 pp`, `t_4 = +6.52`, `p_raw = 0.00286`, `p_holm = 0.01429` per-metric, `5/0/0`); `@48` reaches **`36.67 ± 3.99%`** vs `25.83 ± 3.99%` (`+10.83 pp`, `t_4 = +4.82`, `p_raw = 0.00854`, `p_holm = 0.04269` per-metric, `5/0/0`); `@16` is `38.33 ± 5.18%` vs `28.96 ± 5.12%` (`+9.38 pp`, `p_raw = 0.02247`, `p_holm = 0.08987`, `5/0/0`).
  - **Prose BPB (`e2e_k1`):** `0.719 ± 0.079` vs `0.719 ± 0.130` (`−0.0003`, `95% CI [−0.2119, +0.2114]`, `p_holm = 1.00000`; near-zero point estimate, equivalence not established).
- **Honest Negative — Stop-Gradient Decoupling Erases Rear `SalienceKVSWABlock` Recall:**
  - Every decoupled `tau = 1` cell on `tmt0x6+swa_rear_salience_kv` drops to near-chance (`25.00–29.06%` beyond-window, `25.42–30.00%` `@16`, `−9.90` to `−13.96 pp` vs `e2e_k1` with `0/5/0` losses in `6/6` cells; `4/6` Holm-significant on `recall_beyond`, `5/6` on `@80`). Family B (`salience_kv − swa`) at matched decoupled regimes is null/negative (`0/4` significant, `−0.52` to `−3.02 pp`).
  - **Write-availability vs retrieval decoupling:** Even with **`69.8%`** bank hit `@48` and **`46.0%`** `@80` (`95–100%` `@48` on seeds `28412`/`28423`), `local_ce_k4_1124_tau1` scores `25.00 ± 1.77%` beyond-window — motivating Stage-0 (`early_stage_kv`) placement in Wave 31.
  - **Stop-gradient boundary feature alignment (`norm_mse`, `next_stage`, `w = 0.10`):** Null across all `8` Family C contrasts (`0/40` metric-contrasts Holm-significant, `p_holm >= 0.23277`; `align_k4 − local_ce_k4` `+2.60 pp`, `p_holm = 0.57655`; `align_k2 − local_ce_k2` `+0.00 pp`, `p_holm = 1.00000`).
- **Analytic Stage Memory, Discrete-Event DAG Schedule, & Measured RSS:**
  - Analytic full-inventory (`stage_mem_kind = 'analytic_full_inventory'`) peak stage memory drops from `453.9 KB` (`e2e_k1`) to **`302.6 KB` (`−33.3%`)** under `local_ce_k4` / `align_k4` (`+2.19 KB` KV bank state), beating `diffusion_k4` (`403.5 KB`) by `−25.0%`. Measured process `Peak RSS` (`ru_maxrss`) is `94.3–180.3 MB`.
  - Idealized discrete-event DAG model (`src/tmt/runtime/d51_heavy_rear_k4_eager.py:259`) gives `0.0%` sync bubble and `1.47×` (`K = 2`) / `1.50×` (`K = 4`) speedup at `c = 4`, whereas the sequential CPU trainer (`src/tmt/runtime/w30_salience_kv_pipeline.py:604`) recomputes current-batch activations with lagged weights (`M2` scope disclosed).

## Post-Audit Scope & Remediation Disclosures (`M1`/`M2`/`L1`/`L2` Closed)
1. **`M1` (Holm scope):** Headline `p_holm` values reflect the frozen code's per-metric Holm adjustment (`m = 4–8` per table). Under conservative pooled-metric family adjustment within each of the four named families, `e2e_k1` `recall_beyond` (`+14.27 pp`) remains significant (`p ≈ 0.0338`), `@48` and `@80` become nonsignificant, and Family A drops from `13/50` to `0/50`.
2. **`M2` (Trainer vs DAG simulator):** Explicit disclosure that `sim_*` metrics describe the idealized cached-boundary DAG schedule rather than the sequential CPU trainer's lagged-weight recomputation.
3. **`L1`/`L2`:** Added explicit non-equivalence CI qualifier on `e2e_k1` prose BPB (`[−0.2119, +0.2114]`) and verified `192/192` Markdown table rows against raw outputs.

## LF-Normalized SHA-256 Digest Manifest (`bf3b4e119ce9d9ff1cbb85cf833cb99ac012e085`, `4/4` Verified)
- `src/tmt/runtime/w30_salience_kv_pipeline.py`: `8d7bf14302cb75ff33b7a8172aaff1badcd6cf283b5c51b3aa6bf92c89af40c0`
- `scripts/run_w30_salience_kv_pipeline.py`: `4ba9c56ea84cca769931d7e633dbb40165ee52a8e135b7462ea0408f15860e59`
- `test/runtime/test_w30_salience_kv_pipeline.py`: `2e2b2f2cfd0d4eb9b5e2cf24a824a190f48b47b1d6c85765a44fda8e816f8331`
- `docs/w30-d51-d52-salience-kv-pipeline-recall-prereg.md`: `ec4637684d9732da88b8585f9a64c226265e07546174ff3d8a49bb0c6f3f4bee`
