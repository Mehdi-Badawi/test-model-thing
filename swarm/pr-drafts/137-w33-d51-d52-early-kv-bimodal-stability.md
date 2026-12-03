> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w33-d51-d52-early-kv-bimodal-stability` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b5543422ee648ee2183251e02cebb6d48eeedd4d` *(report/remediation chain through Note 5 over freeze `5106d76240817779c321716fa9b0a2bace422186` based on `origin/feat/w32-d51-d52-early-kv-bpb-scaling` @ `f01d8a2ba7c0edd9189402fdf032790b3b6b47d9`; `0` bytes diff on `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md` and ALL Wave 26–32 / pre-existing files vs `5106d76240817779c321716fa9b0a2bace422186`; lines `1–317` of `docs/w33-d51-d52-early-kv-bimodal-stability.md` byte-identical to `1a9e41d2` [`6dc115fadc09b8327a81cca42b447344eaecdf12dae8f1ace404d0f78fff12fa`] with all `120` original table lines intact; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, Codex `9/10`, `0` blockers)** (`VPS-REAUDIT5-CODEX-W33-D51-D52-BIMODAL-STABILITY`, `mcp:launch:508eecd51016423ceef63d55ee8e556818c4671149fdd378b5f2a243895352d5`, `codex/gpt-6.2-sol`, **`886 passed, 0 failed, 0 skipped in 510.09s (0:08:30)`** native Linux VPS CPU incl. `test_optimizer_traces_once`; `6/6` LF SHA-256 digests and all prior findings `M1`/`L1`/`L2` verified closed)

# PR Title: `D#51` × `D#52`: Stabilizing Bimodal Early-Stage `SalienceKV` Recall in Zero-Cross-Stage-Gradient `K = 4` Pipelines (`n = 8`)

## Summary & Honest Null Held-Out Results (`(41201, 41212, 41223, 41234, 41245, 41256, 41267, 41278)`, `cohort_sha = 3cd66856aeaba979`, `n = 8`, `df = 7`, `406.3 s`, Backbone Spread `1.10% <= 2.00%`)
Wave 33 (`feat/w33-d51-d52-early-kv-bimodal-stability`) tests whether Stage-0-only gate warm-up (`warm25` `0.25`, `warm50` `0.50`) or annealed exploration noise (`warm_explore` `0.25` + `2.00 -> 0.50`) stabilizes bimodal beyond-window recall in a `K = 4` zero-cross-stage-gradient (`pair_lnh0_k4_2123_tau1`, `[2,1,2,3]`) early-stage `SalienceKV` pipeline, without altering inference parameters (`28,305–28,616` backbone params, `1.10% <= 2.00%` spread; training-only `LocalCEHead` adds `24,081–25,635` params, `88.50%` total training spread disclosed outside the backbone gate).

- **Honest Null Headline:** None of the three Stage-0 interventions differs significantly from Wave 32 reference `pair_lnh0_k4_2123_tau1` on any metric under either per-metric Holm or pooled-family Holm (all Family A `p_holm = 1.00000`, every 95% paired CI spans zero). On the pre-registered primary beyond-window recall metric: `warm25` **`+6.71 pp`** (`95% CI [-19.53, +32.94] pp`, `p_raw = 0.56470`, `p_holm = 1.00000`), `warm50` **`-0.20 pp`** (`[-26.31, +25.92] pp`, `p_holm = 1.00000`), `warm_explore` **`+4.04 pp`** (`[-16.20, +24.27] pp`, `p_holm = 1.00000`). Across all three families (A/B/C), the smallest per-metric `p_holm` is `0.15426` (`Family C`: `warm25 - swa_1124` on `recall_span48`: `+20.18 pp`, `p_raw = 0.03856`; `recall_beyond`: `+19.86 pp`, `p_raw = 0.04996`, `p_holm = 0.19984`).
- **Binding Reliability (Bimodality Persists):** Collapsed seeds (`<= 30%` beyond-window recall out of `8`): reference `4/8`, `warm25` `2/8`, `warm50` `4/8`, `warm_explore` `5/8` (`warm25` vs ref paired exact McNemar `p = 0.625`, Fisher exact `p = 0.60839`; `1/8` bound `>= 90%` for ref/`warm25`/`warm_explore`, `0/8` for `warm50`).

Means ± sample SD across the `8` held-out seeds (`--workers 3`, `nice -n 10`, CPU MLX):

| Backbone | Regime | Partition | Recall `@16` | Recall `@48` | Recall `@80` | Beyond (`@48/80`) | Prose BPB | Bank Hit `@48/80` | Salience Gap | Bound (`>=90%`) | Collapsed (`<=30%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0x7+swa` | `local_ce_k4_1124_tau1` | `[1,1,2,4]` | `29.17 ± 4.49%` | `26.43 ± 4.16%` | `26.95 ± 4.84%` | `26.69 ± 3.86%` | `0.849 ± 0.089` | `n/a` | `n/a` | `0/8` | `6/8` |
| `early_stage_kv` | `e2e_k1` | `[8]` | `54.04 ± 29.31%` | `54.04 ± 27.56%` | `52.08 ± 25.83%` | `53.06 ± 26.49%` | `0.684 ± 0.115` | `83.9% / 65.8%` | `+1.94 ± 1.40` | `0/8` | `2/8` |
| `early_stage_kv` | `pair_lnh0_k4_2123_tau1` | `[2,1,2,3]` | `40.62 ± 24.93%` | `41.02 ± 26.70%` | `38.67 ± 26.48%` | `39.84 ± 26.48%` | `0.848 ± 0.209` | `88.9% / 72.7%` | `+3.04 ± 1.57` | `1/8` | `4/8` |
| `early_stage_kv` | `warm_k4_2123_tau1` | `[2,1,2,3]` | `48.70 ± 25.12%` | `46.61 ± 22.91%` | `46.48 ± 24.88%` | `46.55 ± 23.73%` | `0.822 ± 0.136` | `88.3% / 73.2%` | `+3.11 ± 1.99` | `1/8` | `2/8` |
| `early_stage_kv` | `warm50_k4_2123_tau1` | `[2,1,2,3]` | `42.06 ± 16.37%` | `39.84 ± 17.15%` | `39.45 ± 16.23%` | `39.65 ± 16.51%` | `0.826 ± 0.140` | `70.8% / 54.9%` | `+1.74 ± 2.36` | `0/8` | `4/8` |
| `early_stage_kv` | `warm_explore_k4_2123_tau1` | `[2,1,2,3]` | `42.45 ± 30.76%` | `44.92 ± 30.12%` | `42.84 ± 30.02%` | `43.88 ± 30.04%` | `0.808 ± 0.107` | `83.2% / 64.8%` | `+2.65 ± 2.63` | `1/8` | `5/8` |

## Key Methodological Disclosures & Post-Hoc Diagnostics
- **Why Interventions Did Not Generalize (Post-Hoc):** Negative digit-salience gap only occurred on `0/8` held-out reference seeds (`4/32` decoupled arm-seeds total), whereas most collapses (`10/15`) were bank misses with positive salience gap and `5/15` were retrieval failures with `bank_hit @48 >= 0.9`. Across decoupled early arms, per-seed beyond recall correlated `r = +0.59 .. +0.84` with salience gap. Furthermore, `early_stage_kv::e2e_k1` is itself bimodal on this cohort (`2/8` collapsed, `21.9%..85.9%`, SD `26.49 pp`).
- **BPB Non-Inferiority & Gap to E2E:** Prose BPB deltas vs reference (`-0.0260`, `-0.0219`, `-0.0395`) satisfy the pre-declared `< +0.10` non-inferiority convention; the `+0.1242 .. +0.1637` BPB gap relative to `e2e_k1` matches Wave 32's direction (`+0.148`) without reaching significance here (`p_holm = 0.24426`).
- **Cross-Stage Gradient Verifier Scope (`H1`):** Held-out logged `0 / 1600` using the float32 sum-of-squares verifier; post-freeze remediation hardened `verify_zero_cross_stage_gradient` (`not math.isfinite` and `max_abs > 0.0`, tested at `NaN`, `+/-Inf`, and `1e-30`) without rerunning held-out.
- **Non-Blocking Low Audit Notes (`0/0/0/2`, `VPS-REAUDIT5-CODEX-W33`):**
  - `L1` (`w33_early_kv_stability.py:484`): direct calls to `write_json_excl(Path('.'))` or `write_json_excl(Path('/'))` raise `ValueError` inside `with_name()` instead of `ValidationError` (the held-out guard rejects both pre-lock).
  - `L2` (`w33_early_kv_stability.py:493`, pre-existing): if exclusive `os.open(..., O_EXCL)` fails with `FileExistsError`, cleanup attempts `os.unlink` on the existing path.

## Verified Audit History & LF SHA-256 Manifest (`b5543422`)
- **Freeze Commit:** `5106d76240817779c321716fa9b0a2bace422186` (W32 base `f01d8a2ba7c0edd9189402fdf032790b3b6b47d9`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w33-d51-d52-early-kv-stab/`, untracked):** `held_out_w33_d51_d52_early_kv_stability.json` (`ff3567b75bc9a654781b4a67a269e9e8cbb29351678d5f769fc9e0a185165018`).
- **Tracked HEAD Files (`b5543422ee648ee2183251e02cebb6d48eeedd4d`, LF-normalized SHA-256):**
  - `docs/w33-d51-d52-early-kv-bimodal-stability.md`: `40207e8845c3aace6c7a512e9d73649dd0e862316032aff660a2907fd1c5d169` *(lines `1–317` prefix SHA-256 `6dc115fadc09b8327a81cca42b447344eaecdf12dae8f1ace404d0f78fff12fa`)*
  - `docs/w33-d51-d52-early-kv-bimodal-stability-prereg.md`: `42067f68bc6bd0987502bbc98e071744d6a2661385f5a70f32c6e1486e367d1e`
  - `src/tmt/runtime/w33_early_kv_stability.py`: `a374f618f187cb06fcef5b012befa779c0e16bd719c3a9fb97aea7a7ee1581d6`
  - `scripts/run_w33_early_kv_stability.py`: `a848136ce5746d4aa58fd15dfe29175f2ca506a90bc2009ae137e96971e7ec21`
  - `test/runtime/test_w33_early_kv_bimodal_stability.py`: `c78c15d17546b6a30256bede35cba18dd4ecdaa0a3d9da66b321636aa8a22d92`
  - `test/runtime/test_w33_early_kv_stability.py`: `7c220379dd0c1a578ad3a74fa0b53fa2ce4baf5d456e9ca4d191a7fa58fdce24`
