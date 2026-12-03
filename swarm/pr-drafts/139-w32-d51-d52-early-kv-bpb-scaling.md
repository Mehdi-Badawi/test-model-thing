> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w32-d51-d52-early-kv-bpb-scaling` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `35c5a9c7fb87f16456f484aeb12a441d8977ee0c` *(post-audit remediation chain through Note 8 over `cfb11cab1b9d9f0a479ae7b620fde828637c3c72` and freeze `fdbeb56d46bb714de399163d8845db4de0636e36`; `0` bytes diff on `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` and all non-W32 files vs `fdbeb56d46bb714de399163d8845db4de0636e36`; lines `1–325` of `docs/w32-d51-d52-early-kv-bpb-scaling.md` byte-identical to `cfb11cab` [`2999afdbf560c138a7163a0f8c6250e5b03241fc16deb0d048e6eb05f22b92d3`] with all `114` original table lines intact; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `9.5/10`, `0` blockers)** (`VPS-REAUDIT8-CODEX-W32-D51-D52-EARLY-KV-BPB`, `mcp:a6376a4a-a1c0-4bb6-8d12-a6071ea89e46`, `codex/gpt-6.2-sol`, **`817 passed, 0 failed, 0 skipped in 483.55s (0:08:03)`** natively on Linux VPS CPU incl. `test_optimizer_traces_once`; `5/5` LF SHA-256 digests and all prior `M1`/`L1` closures verified; sole Low is stylistic `os.open` inside `try/finally` with post-open guard verifying zero unlinks on real and mocked collisions)

# PR Title: `D#51` × `D#52`: Closing the Prose BPB Penalty in Zero-Cross-Stage-Gradient `early_stage_kv` `K = 4` Pipelines (`n = 8`)

## Summary & Held-Out Results (`(33401, 33412, 33423, 33434, 33445, 33456, 33467, 33478)`, `cohort_sha = 62a0d7853533e143`, `n = 8`, `df = 7`, `434.4 s`, `--workers 3`, `nice -n 10`)
Wave 32 (`feat/w32-d51-d52-early-kv-bpb-scaling`) builds strictly additively over Wave 31 (`4fc2db84` -> freeze `fdbeb56d`) to test whether pairing `[salience_kv, tmt0]` in Stage `0` (`pair_k4_2114_tau1`, partition `[2,1,1,4]`) plus an RMSNorm-scaled detached Stage-0 rear residual (`pair_lnh0_k4_2114_tau1`, `pair_lnh0_k4_2123_tau1`) closes the Wave 31 prose BPB penalty in zero-cross-stage-gradient `K = 4` pipelines at matched backbone parameter budget (`28,305` `tmt0x7+swa` `dim = 32` vs `28,616` `early_stage_kv` `dim = 30`, `1.10% <= 2.00%`; `2.19 KB` KV bank state; training-only `LocalCEHead` adds `24,081–25,635` params -> `90.57%` disclosed total training-param spread outside the backbone gate; exact `0 / 1600` cross-stage gradient leak steps per decoupled cell).

| Backbone | Regime | Partition | Cross-Stage Grad | Recall `@16` | Recall `@48` | Recall `@80` | Beyond (`@48/80`) | Prose BPB | Bank Hit `@48/80` | Peak Stage Mem | Sim Bubble (`c=0/4`) | Sim Speedup (`c=0/4`) | Peak RSS | Train tok/s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0x7+swa` | `e2e_k1` | `[8]` | `E2E` | `29.95 ± 3.89%` | `29.43 ± 5.30%` | `26.04 ± 4.13%` | `27.73 ± 4.19%` | `0.710 ± 0.083` | `n/a` | `484.3 KB` | `0.0% / 0.0%` | `1.00x / 1.00x` | `167.7 MB` | `3,758 ± 249` |
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | `0.0` | `28.12 ± 3.94%` | `29.30 ± 4.47%` | `27.86 ± 2.77%` | `28.58 ± 1.73%` | `0.832 ± 0.088` | `n/a` | `322.9 KB` | `0.0% / 0.0%` | `1.00x / 1.01x` | `165.2 MB` | `2,206 ± 126` |
| `early_stage_kv` | `e2e_k1` | `[8]` | `E2E` | `51.95 ± 29.15%` | `50.91 ± 29.89%` | `47.40 ± 28.18%` | `49.15 ± 28.81%` | `0.689 ± 0.132` | `66.4% / 47.1%` | `454.0 KB` | `0.0% / 0.0%` | `1.00x / 1.00x` | `165.8 MB` | `3,872 ± 201` |
| `early_stage_kv` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | `0.0` | `43.10 ± 23.90%` | `44.27 ± 22.53%` | `42.97 ± 22.33%` | `43.62 ± 22.34%` | `1.150 ± 0.273` | `75.9% / 62.4%` | `302.7 KB` | `0.0% / 0.0%` | `1.00x / 1.01x` | `173.2 MB` | `2,287 ± 33` |
| `early_stage_kv` | `pair_k4_2114_tau1` | `[2,1,1,4]` | `0.0` | `59.90 ± 26.63%` | `58.46 ± 27.00%` | `57.03 ± 30.30%` | **`57.75 ± 28.46%`** | `0.881 ± 0.155` | `85.8% / 71.6%` | `302.7 KB` | `0.0% / 0.0%` | `1.00x / 1.01x` | `169.7 MB` | `2,268 ± 38` |
| `early_stage_kv` | `pair_lnh0_k4_2114_tau1` | `[2,1,1,4]` | `0.0` | `57.55 ± 28.23%` | `57.42 ± 29.13%` | `55.60 ± 30.16%` | `56.51 ± 29.56%` | **`0.838 ± 0.163`** | `85.8% / 71.6%` | `353.1 KB` | `0.0% / 0.0%` | `1.00x / 1.01x` | `167.1 MB` | `2,263 ± 45` |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | `0.0` | `55.86 ± 28.68%` | `57.68 ± 28.58%` | `55.86 ± 30.74%` | `56.77 ± 29.55%` | **`0.836 ± 0.156`** | `85.8% / 71.6%` | `302.7 KB` | `0.0% / 0.0%` | `1.00x / 1.01x` | `175.7 MB` | `2,142 ± 31` |

### Key Paired Contrasts (`df = 7`, Per-Metric vs Pooled Holm)
- **Prose BPB Penalty Cut ~`68%`, Not Closed:**
  - `pair_lnh0_k4_2114_tau1` vs `local_ce_k4_1124_tau1`: **`-0.3118`** (`95% CI [-0.5420, -0.0817]`, `0/8/0`, **`p_holm = 0.04834` per-metric**, `0.34478` pooled).
  - `pair_lnh0_k4_2123_tau1` vs `local_ce_k4_1124_tau1`: **`-0.3134`** (`95% CI [-0.5340, -0.0928]`, `0/8/0`, **`p_holm = 0.04834` per-metric**, `0.29005` pooled).
  - `pair_k4_2114_tau1` vs `local_ce_k4_1124_tau1`: `-0.2683` (`95% CI [-0.5028, -0.0337]`, `1/7/0`, `p_raw = 0.03042`, `p_holm = 0.06084` per-metric, `0.66928` pooled).
  - Residual effect (`pair_lnh0_k4_2114_tau1 - pair_k4_2114_tau1`): **`-0.0436`** (`95% CI [-0.0670, -0.0201]`, `0/8/0`, **`p_holm = 0.01594` per-metric**, `0.07970` pooled).
  - Remaining gap vs `early_stage_kv::e2e_k1` (`0.689`): **`+0.149`** (`pair_lnh0_2114`) and **`+0.148`** (`pair_lnh0_2123`) BPB (`p_holm = 0.03586` each per-metric; only Family B W31-vs-E2E `+0.461` gap `p_pooled = 0.01027` survives pooled Holm).
- **Beyond-Window Recall (`@48/80`):**
  - `pair_k4_2114`: `+14.13 pp` (`[-3.78, +32.03]`, `p_holm = 0.52166`); `pair_lnh0_2114`: `+12.89 pp` (`[-5.35, +31.13]`, `p_holm = 0.52166`); `pair_lnh0_2123`: `+13.15 pp` (`[-4.46, +30.76]`, `p_holm = 0.52166`). Consistent with recall retention under the pre-declared `-15 pp` lower-CI convention, without demonstrating a recall gain.

## Honest Limitations & Audit Closure (`0/0/0/1`)
- **Non-Replication of W31 Absolute Recall & Bimodality:** `early_stage_kv::local_ce_k4_1124_tau1` scored `43.62 ± 22.34%` beyond-window recall here vs `82.50 ± 23.86%` in Wave 31 (`33201..33245`), with per-seed recall spanning `25.5%` to `100.0%` (`±22–30 pp` SD).
- **Multiplicity & Training-Capacity Scope:** Family A BPB reductions hold under the pre-registered per-metric Holm family only (not pooled Holm); decoupled arms also train `24,081–25,635` discarded `LocalCEHead` parameters vs `0` in `e2e_k1`.
- **Remediation Chain (`cfb11cab -> 35c5a9c7`):** Closed fixed `24`-byte `.w32tmp.<16hex>` staging basename, `<= 4095`-byte sibling `PATH_MAX` check, strict UTF-8 rejection of all `U+D800–U+DFFF` surrogates (including `U+DC80–U+DCFF`), leafless `Path('.')`/`Path('/')` rejection, path-identity test, and `O_EXCL` `FileExistsError` no-unlink guard (`83 passed in 17.86s` Host R WSL1; **`817 passed, 0 failed, 0 skipped in 483.55s`** VPS Linux CPU).

## Verified LF SHA-256 Manifest (`35c5a9c7fb87f16456f484aeb12a441d8977ee0c`)
- **Freeze Commit:** `fdbeb56d46bb714de399163d8845db4de0636e36` (`0` bytes diff on `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md` and all non-W32 files).
- **Tracked HEAD Files (`35c5a9c7fb87f16456f484aeb12a441d8977ee0c`, LF-normalized SHA-256):**
  - `docs/w32-d51-d52-early-kv-bpb-scaling.md`: `4b742d34a0370825bd136ae29baaf22eccf74e5e05078d899c73cdd368b7315a` *(lines `1–325` prefix SHA-256 `2999afdbf560c138a7163a0f8c6250e5b03241fc16deb0d048e6eb05f22b92d3`)*
  - `docs/w32-d51-d52-early-kv-bpb-scaling-prereg.md`: `857ddf08adcd1024169f7d646eacfd1fe119429af204239191e05303a656889c`
  - `scripts/run_w32_early_kv_bpb_scaling.py`: `991cc8dcda88f5591994c5661f5c89687eceac67a2a09bfc9f350469b7c0ed03`
  - `src/tmt/runtime/w32_early_kv_bpb_scaling.py`: `24b3b65fc916a9b6dbd6d0cb112829456a41c612a6adda345013ce8538b5f946`
  - `test/runtime/test_w32_early_kv_bpb_scaling.py`: `a72bbaae4e8ab899e1a1d523a40e6119fbbb9647a633fe162d2b9c010e96e40a`
