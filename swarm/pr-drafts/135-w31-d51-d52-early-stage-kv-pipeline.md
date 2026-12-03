> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w31-d51-d52-early-stage-kv-pipeline` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `a77db6fe37b772c799b4dbe99f5066d4b1c6085a` *(docs-only line `:24` M3 closure over `449c47fb89f2af032f9c44875767a80af0cfbebd`, remediation chain over freeze `f870fe932cf820ee2cff566034b867da25e2352c`; `git diff --binary f870fe932cf820ee2cff566034b867da25e2352c..HEAD -- src/tmt/runtime/w31_early_kv_pipeline.py docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` is `0` bytes; `git diff --binary 449c47fb89f2af032f9c44875767a80af0cfbebd..HEAD -- src/ test/ scripts/ docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` is `0` bytes; `130/130` table lines byte-identical; `0` held-out reruns; `0` `.local` emails across all `8` branch commits; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Final Re-Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 0 Low`, Codex `10/10`)** (`VPS-REAUDIT5-CODEX-W31-D51-D52-EARLY-KV`, `codex/gpt-6.2-sol`, **`737 passed, 0 failed, 0 skipped in 426.71s (0:07:06)`** native Linux VPS CPU; Note 6 LF digests `043ba2e0...` & `001fe53e...` matched bit-for-bit; `0` whole-word overclaims pre-Note-1)

# PR Title: `D#51` × `D#52`: Early-Stage `SalienceKVSWABlock` & Periodic Retrieval Feedback in Decoupled `K = 4 [1,1,2,4]` Async Pipelines (`n = 5`)

## Summary & Held-Out Results (`(33201, 33212, 33223, 33234, 33245)`, `n = 5`, `df = 4`, `3` Workers, `nice -n 10`, `359.5 s`, `Peak RSS = 163.6–183.2 MB`)
Wave 31 (`feat/w31-d51-d52-early-stage-kv-pipeline`) builds strictly additively (`0` bytes diff on `35c8e37e`) to test whether beyond-window associative recall collapsed under Wave 30 stop-gradient `tau = 1` pipeline decoupling (`25.00–29.06%`) can be recovered in 8-layer `K = 4 [1,1,2,4]` pipelines at matched parameter budget (`28,305–28,616` params, `+1.10% <= 2.00%`, `2.19 KB` KV bank state) by either moving `SalienceKVSWABlock` to Stage `0` (`early_stage_kv`, exact `0.0` cross-stage gradients) or adding `1`-in-`8` (`12.5%`, `25/200` sync steps) periodic synchronous E2E feedback (`periodic_fb_k4_1124_tau1`).

- **`early_stage_kv::local_ce_k4_1124_tau1` (Pure Decoupled Stage-0 KV):**
  - **Beyond-Window Recall (`@48/80`):** **`82.50 ± 23.86%`** (`@16 = 78.96%`, `@48 = 82.08%`, `@80 = 82.92%`) — **`+54.17 pp`** vs `rear_salience_kv::local_ce_k4_1124_tau1` (`28.33 ± 3.62%`, `95% Paired CI [+24.36, +83.97] pp`, `t = +5.05`, `p_raw = 0.00725`, **`p_holm = 0.03571`** under the preregistered per-metric Family A Holm correction, `5/0/0` seeds; `@80` `+55.21 pp`, `p_holm = 0.02574`; `0` contrasts survive the stricter pooled Holm across metrics).
  - **KV Bank & Isolation:** **`100.0% / 100.0%`** bank hit (`@48/80`), exact `0.0` cross-stage gradient on `100%` of steps, `301.5 KB` decoupled analytic stage memory (`-33.3%` vs `452.2 KB` `e2e_k1`), `0.0% / 0.0%` simulated effective bubble (`1.00x / 1.01x` speedup at `c = 0 / 4`).
  - **Prose BPB Tradeoff:** `1.177 ± 0.169` vs `early_stage_kv::e2e_k1` (`0.700 ± 0.070`, **`+0.4776`**, `[+0.2099, +0.7453]`, `t = +4.95`, **`p_holm = 0.04646`**, `5/0/0`).
- **`early_stage_kv::h0_fwd_k4_1124_tau1` (Stop-Gradient Stage-0 Boundary Residual, `alpha = 0.5`):**
  - **Beyond-Window Recall (`@48/80`):** **`82.40 ± 23.69%`** (`+54.06 pp` vs `rear_local_ce`, **`p_holm = 0.03571`**; observed `-0.10 pp` vs `early_local_ce`, `95% Paired CI [-1.06, +0.86] pp`, `p_holm = 0.95324`; non-significant, equivalence not established).
  - **Prose BPB & Memory:** `1.109 ± 0.152` (`-0.0685` vs `early_local_ce`, `[-0.1349, -0.0020]`, `p_raw = 0.04591`, `p_holm = 0.13772`, `0/5/0`); `351.8 KB` analytic stage memory, `100.0% / 100.0%` bank hit.
- **`periodic_fb_k4_1124_tau1` (`12.5%` Sync, `87.5%` Decoupled):**
  - On `rear_salience_kv`: `27.71 ± 4.04%` beyond-window recall (`-0.62 pp` vs `rear_local_ce`, `p_holm = 0.95324`), still losing to `rear_salience_kv::e2e_k1` (`-7.71 pp` at `@16` `p_holm = 0.04592` and `@80` `p_holm = 0.04749`), while inflating worst-case sync memory to `452.2 KB` (`482.4 KB` for `tmt0x7+swa`) and adding `9.4% / 10.9%` simulated effective bubble (`0.89x / 0.73x` speedup).
  - On `early_stage_kv`: `63.02 ± 30.82%` beyond-window recall (`-19.48 pp` vs `early_local_ce`, `p_raw = 0.09906`, `p_holm = 0.29718`, non-significant; `1/4/0` seeds) and `1.084 ± 0.219` prose BPB (`-0.0938`).

## Honest Limitations & Scope
- **Seed Heterogeneity / Bimodal Cohort Sensitivity:** Per-seed `early_stage_kv::local_ce_k4` beyond-window recall spanned `49.5%` (`33201`) to `100.0%` (`33212`), giving `±23.86%` SD at `n = 5` (`df = 4`). Follow-up Wave 32 later observed `43.62%` on an independent cohort, confirming seed-cohort sensitivity.
- **Unestablished Comparisons & Mechanism:** Superiority over `early_stage_kv::e2e_k1` (`58.96 ± 21.82%`, `+23.54 pp`, `[-1.87, +48.95]`, `p_holm = 0.37092`), harm from `early_periodic_fb` (`p_holm = 0.29718`), equivalence between `h0_fwd` and `local_ce` (`p_holm = 0.95324`), and whether the 1-layer Stage-0 gradient path specifically causes the gain remain unestablished hypotheses.
- **Analytic Memory/Schedule Models & CPU Emulation:** `decoupled_step_mem_peak_bytes`, `sync_step_mem_peak_bytes`, and `sim_*` (`sim_schedule_kind = 'analytic_discrete_event_dag'`) are deterministic analytic models, not multi-GPU measurements. The single-process CPU trainer uses `lagged_weight_recomputation`.

## Verified Audit History & LF SHA-256 Manifest (`a77db6fe`)
- **Freeze Commit:** `f870fe932cf820ee2cff566034b867da25e2352c` (`src/tmt/runtime/w31_early_kv_pipeline.py` & `docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md` unchanged at `a77db6fe`).
- **Held-Out Artifacts (gitignored):** `runs/held_out_w31_early_kv_pipeline.json` (`cb11c247208588be4681bf3d7d78518383acb0885669fd543fd2a667a025e4f0`), `runs/held_out_w31_d51_d52_early_kv_pipeline.lock` (`69ed8e0ecaecdb68fd1cdf341984d8ba72c7e356efe527a7685f955c88efda91`).
- **Tracked HEAD Files (`a77db6fe37b772c799b4dbe99f5066d4b1c6085a`, LF-normalized SHA-256):**
  - `src/tmt/runtime/w31_early_kv_pipeline.py`: `3052eef92f74a19f5583384d01c0becc96ee4f5702a3726aca0b444ba7d166d4`
  - `scripts/run_w31_early_kv_pipeline.py`: `e79350e9f5c8c8bd222fe7b10e122b77e756ebb7773d2c6782f5cc088ddc6d4c`
  - `test/runtime/test_w31_early_kv_pipeline.py`: `2a28b7fb8468e6f7512d12c490ce6d3e898bffb0685b3b6f9c83591b2379142e`
  - `docs/w31-d51-d52-early-stage-kv-pipeline-prereg.md`: `b6492858540961379d5e85bcab0810769eb50cf161e9ed663ff1daee51acd491`
  - `docs/w31-d51-d52-early-stage-kv-pipeline.md`: `20de598fc5e5f16c1985ae1ed2b8fd6cda554537bae8ad776447a7bc6afc89b8` *(pre-Note-6 prefix `001fe53eaae20d03fc58cac6d66a3c2af58f7a09e84e5ebc9da3d96e4758450e`; parent `449c47fb` full doc `043ba2e0b7d85041124a7f81402bc409e3983dd121eaa115fd5dc82e2935c705`)*
