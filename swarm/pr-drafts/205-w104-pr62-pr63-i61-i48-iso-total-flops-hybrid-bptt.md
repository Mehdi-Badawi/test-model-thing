> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w104-pr62-pr63-i61-i48-iso-total-flops-hybrid-bptt` *(local on Host R `DESKTOP-RQ4U46R` `C:\Users\hbada\.t3\worktrees\test-model-thing\feat-w104-pr62-pr63-i61-88694be1d4e38977` pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit Chain:** Head `2a3f38b8f795f38098d24f88c68cae9045d205a0` (`R-W104-FIX6-CLAUDE`) -> `3b83f42cdaad083db4a98c82a5a8b326ab67d26d` (`FIX5`) -> `d6718c686fd4b0271acd5db29f59976f883c077d` (`FIX4`) -> `257b127e5883335a8633c5f40e19a8c0d7de429e` (`FIX3`) -> `cac7085f92fa10781417049f7e5156b74716a2c5` (`FIX2`) -> `fbbd9356c9c44f8ce81ccd4a70c4c719359988a1` (`FIX1`) -> `2ade08dc42105b00677fb8746fe7cf6e77b46fba` (*report*) -> Freeze `09169f0b02f4596dc8d40fd546e9e224a13910bc` *(`9 files changed, 2208 insertions(+)`)* -> Certified Base `e58ef9e9729b2bb5854ba57b4555a02e0a243709` *(`0 B` diff under `src/`, `scripts/w104_recompute.py`, and `pyproject.toml` vs freeze `09169f0b`; `0 B` diff on `docs/w104-pr62-pr63-i61-i48-iso-total-flops-hybrid-bptt.md` vs `cac7085f`, `49,830 B` total; `0` base seed collisions across dev `8932001, 8932012, 8932023` & held-out `10046001..10046078`; `0` held-out reruns; `STATUS_LEN = 0` before & after)*
> - **Experiment Worker (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-15T04:57:36.997Z`, settled Wake #375 `seq 1399720`):**
>   [R-W104-CLAUDE-PR62-PR63-I61-I48-ISO-TOTAL-FLOPS-HYBRID-BPTT: Wave 104 PR#62 x PR#63 x I#61 x I#48 5x2 True Iso-Total-FLOPs & Iso-Effective-Batch (M=B*K=32) Factorial Testing Block Catalog & 3:1 Hybrid Stacking (tmt0, mamba, gdn, mamba+swa 3:1, gdn+swa 3:1) x BPTT Split (B=32,K=1 vs B=1,K=32) with Natural & Zero-Overlap Held-Out Eval (n=8, 10046001..10046078)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:22eb3ee821d324c6fe6de3519320d4f4027fbc4c628296e93ca3bb6519828282)
> - **Initial Cross-Family Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T05:54:07.084Z`, settled Wake #376 `seq 1400302`):**
>   [R-AUDIT-CODEX-W104: Independent Cross-Family Code, Method, Statistical, True Iso-Total-FLOPs, Hybrid-Stacking, Natural/Zero-Overlap Eval, Replay & Full WSL1 Pytest Audit of Wave 104 (2ade08dc, freeze 09169f0b)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:bbde5e215d52a96d6d158caecb70805988d3fe936d53779dda79a30e8842143e) *(`NEEDS REMEDIATION · 8/10` — `B0/M2/m3/I2`)*
> - **Final Remediation (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`, completed `2026-12-15T16:53:13.694Z`, settled Wake #387 `seq 1406380`):**
>   [R-W104-FIX6-CLAUDE: Permanently Close N1 via Pre-Import Frozen Guard & Verified Source-Only tmt Loader on Wave 104 (3b83f42c)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:894825fd1aea7d8511cb6c764a391270a579d9badaa4b7ed1ab15191b0763e64) *(`2a3f38b8f795f38098d24f88c68cae9045d205a0`: closed remaining `N1` Major #1 & #2)*
> - **Final Independent Cross-Family Re-Audit #6 (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-15T17:55:21.564Z`, settled Wake #388 `seq 1406843`):**
>   [R-REAUDIT6-CODEX-W104: Read-Only Independent Cross-Family Re-Audit #6 of Wave 104 Remediation (2a3f38b8 over 3b83f42c, d6718c68, 257b127e, cac7085f, fbbd9356, 2ade08dc & freeze 09169f0b, Full WSL1 Pytest)](t3-thread://v2/b3887ae7-c5d7-40d5-b5e2-3636d09bcfc7/mcp:launch:53f32d6a4442a23fb61e4c1ee85e0b70dcada91ec789881f38a1b38735b423a5)
> - **Audit Verdict:** **`APPROVED · 10/10` (`Blocker 0 · Major 0 · Minor 0 · Info 0` at `2a3f38b8f795f38098d24f88c68cae9045d205a0`; cleared PR Draft #205 to unhold and stage; `14/14` CLI probes matched; focused `205 passed, 0 deselected` under both `umask 0077` [`225.63 s`] and `umask 0022` [`177.59 s`]; native `--mode audit --verify-report true` exit `0` [`75.139 s`, `80` cells, `6,592` arrays, `0.0` drift]; standalone `scripts/w104_recompute.py -I -S -B` exit `0` [`0.748 s`, `217` Holm tests, `43` rejections, `max_discrepancy = 0.0`]; full WSL1 CPU pytest `4,964 passed, 1 skipped [WSL1 renameat2(RENAME_NOREPLACE)], 0 failed, 0 deselected in 1,173.57 s`; `4/4 SHA256SUMS OK f2312daacba3b1faafe6440f41ea02527dc169660b0fb319699093c6602ed73b` before & after)**

# PR Title: `PR#62 × PR#63 × I#61 × I#48`: Wave 104 `5 × 2` True Iso-Total-FLOPs & Iso-Effective-Batch (`M = B * K = 32`) Factorial Testing Block Catalog, `3:1` Hybrid Stacking & Natural/Zero-Overlap Eval (`n = 8`)

## 1. Summary & Motivation (`10046001..10046078`, `n = 8`, `80` Held-Out Cells)

Wave 103 matched parameter counts (`<= 1.257%`) and dense GEMM MACs (`5,136`) across blocks, leaving up to `34.6%` total modeled FLOPs/transition spread (`gdn` & `swa` carry higher non-dense elementwise/attention FLOPs than `tmt0`/`mamba`). Wave 104 corrects that confound by adjusting FFN hidden width (`H_ffn`) to equalize **total modeled training FLOPs per transition** (`<= 2.5%` registered spread; observed **`0.265176%`** under the uniform `2x` backward model, **`0.352732%`** when repricing AdamW from `15` to `18` scalar ops/param/step), crosses `5` architectures (`tmt0_pscan`, `mamba_diag_pscan`, `gdn_gated`, `mamba_swa_3to1`, `gdn_swa_3to1`) with `2` matched effective-batch `M = 32` training regimes (`b32_k1` vs `b1_k32`), and measures both Natural and Zero-Overlap (`train_only` target-byte mask) held-out eval alongside `ctx_prose`/`ctx_python` and `total_to_target`.

| Architecture | Layers | FFN hidden | Parameters | Forward dense MACs / transition | Forward non-dense FLOPs / transition | Total modeled training FLOPs / transition | Dev-selected peak rate |
|---|---|---|---|---|---|---|---|
| `tmt0_pscan` | `tmt0 x4` | `103` | `23,041` | `18,320` | `6,255` | `139,521.7` | `0.012` |
| `mamba_diag_pscan` | `mamba x4` | `101` | `22,849` | `18,064` | `6,711` | `139,227.7` | `0.018` |
| `gdn_gated` | `gdn x4` | `66` | `21,345` | `16,656` | `9,747` | `139,184.2` | `0.008` |
| `mamba_swa_3to1` | `mamba x3 + swa` | `85` | `21,665` | `16,784` | `9,431` | `139,152.7` | `0.018` |
| `gdn_swa_3to1` | `gdn x3 + swa` | `59` | `20,569` | `15,760` | `11,715` | `139,348.1` | `0.008` |

The single `80`-cell held-out run completed in `/var/tmp/tmt-w104-iso-total-flops-hybrid-bptt` (matching final-eval total modeled FLOPs at `1.746e10–1.750e10` across all `10` arms), yielding **`43/217` Holm-Bonferroni rejections** (`df = 7`, `alpha = 0.05`: `9` `prose_bpb`, `4` `python_bpb`, `1` `python_zero_bpb`, `4` `ctx_prose`, `0` `ctx_python`, `3` `total_to_target`, `22` `throughput`):

- **`gdn_gated` & `gdn_swa_3to1` win decisively under `b1_k32` even at equal total modeled FLOPs:** Under `b1_k32`, **`gdn_swa_3to1/b1_k32` achieved the lowest Prose BPB (`3.48004052`, zero-overlap `3.47565791`), Python BPB (`3.71989812`, zero-overlap `3.86499323`), and highest `ctx_prose` (`0.497849716`)**, while **`gdn_gated/b1_k32` achieved the lowest `total_to_target` (`2.31434481e+09`, vs `tmt0_pscan/b1_k32` `4.95487409e+09`, `p_holm = 0.0357453308`) and highest `ctx_python` (`0.262305019`)**.
- **Strong `b1_k32 - b32_k1` joint-regime advantages concentrate in GDN (`H1`/`H2`):** Both `gdn_gated` (`-0.28838239 BPB`, `p_holm = 0.000148383716`) and `gdn_swa_3to1` (`-0.202365189 BPB`, `p_holm = 0.00101210536`) show strong Prose `K32 - K1` gains (`gdn_gated` Python `-0.188237417 BPB`, `p_holm = 0.00562927261`), whereas `tmt0_pscan`, `mamba_diag_pscan`, and `mamba_swa_3to1` BPB shifts do not survive Holm correction.
- **`3:1` SWA hybridization helps cleanly under `b32_k1` too:** Under `b32_k1`, `gdn_swa_3to1` beats `mamba_diag_pscan` on Prose BPB (`-0.118331879 BPB`, `p_holm = 0.0453053925`) and `tmt0_pscan` on `total_to_target` (`-1.56527775e+09 FLOPs`, `p_holm = 0.0285616278`), while `b1_k32` reduces wall-clock throughput across all `5` architectures (`H1`/`H2`/`H3` `22` rejections).

### Held-Out Arm Means (`n = 8`, `8/8` Hits Across All `10` Arms)

| Arm | `Hits / 8` | `prose_bpb` | `python_bpb` | `python_zero_bpb` | `ctx_prose` | `ctx_python` | `total_to_target` | `throughput` (`kB/s`) | `prose_zero_bpb` | `dense_to_target` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tmt0_pscan/b32_k1` | `8` | `3.77549135` | `3.88752315` | `4.04769017` | `0.187764901` | `0.112093476` | `4.21312764e+09` | `3.20549589` | `3.77210682` | `2.813952e+09` |
| `tmt0_pscan/b1_k32` | `8` | `3.74966697` | `3.86524491` | `4.01512322` | `0.299456292` | `0.128109975` | `4.95487409e+09` | `1.41213876` | `3.74565128` | `3.32046336e+09` |
| `mamba_diag_pscan/b32_k1` | `8` | `3.80073759` | `3.8984321` | `4.07290097` | `0.187460605` | `0.11145506` | `3.95800348e+09` | `2.98336285` | `3.79705604` | `2.60815258e+09` |
| `mamba_diag_pscan/b1_k32` | `8` | `3.72152303` | `3.8499771` | `4.01007438` | `0.300196828` | `0.215930981` | `4.533763e+09` | `1.20441954` | `3.71802099` | `2.99660083e+09` |
| `gdn_gated/b32_k1` | `8` | `3.78516225` | `3.93293441` | `4.13474378` | `0.259419367` | `0.0866187657` | `2.89034268e+09` | `1.9838065` | `3.78204645` | `1.73968589e+09` |
| `gdn_gated/b1_k32` | `8` | `3.49677986` | `3.74469699` | `3.89626978` | `0.37245256` | `0.262305019` | `2.31434481e+09` | `0.845263169` | `3.49360497` | `1.38151526e+09` |
| `mamba_swa_3to1/b32_k1` | `8` | `3.74193151` | `3.86360919` | `4.00083124` | `0.203373671` | `0.120877747` | `3.79394124e+09` | `2.75550446` | `3.73767604` | `2.32022016e+09` |
| `mamba_swa_3to1/b1_k32` | `8` | `3.68604958` | `3.81072728` | `4.03379906` | `0.338140428` | `0.20942872` | `4.69873436e+09` | `1.37375733` | `3.68196222` | `2.88738509e+09` |
| `gdn_swa_3to1/b32_k1` | `8` | `3.68240571` | `3.87172583` | `4.02176137` | `0.281243468` | `0.169081814` | `2.64784988e+09` | `2.00087225` | `3.67919421` | `1.50085632e+09` |
| `gdn_swa_3to1/b1_k32` | `8` | `3.48004052` | `3.71989812` | `3.86499323` | `0.497849716` | `0.239480529` | `2.40060678e+09` | `0.975094041` | `3.47565791` | `1.35561216e+09` |

### Selected Verified Paired Contrasts (`df = 7`, `43/217` Total Holm Rejections)

| Hypothesis | Endpoint | Contrast | Estimate | SE | Raw `p` | Holm `p` | Rejected |
|---|---|---|---|---|---|---|---|
| `H1` | `prose_bpb` | `gdn_gated: K32 - K1` | `-0.28838239` | `0.0174333319` | `7.20309301e-07` | `0.000148383716` | **`True`** |
| `H1` | `prose_bpb` | `gdn_swa_3to1: K32 - K1` | `-0.202365189` | `0.0163248923` | `5.11164325e-06` | `0.00101210536` | **`True`** |
| `H2` | `prose_bpb` | `gdn_gated - tmt0_pscan: K32 - K1` | `-0.262558013` | `0.0205116065` | `4.11763909e-06` | `0.000823527817` | **`True`** |
| `H2` | `prose_bpb` | `gdn_swa_3to1 - tmt0_pscan: K32 - K1` | `-0.176540812` | `0.0187446627` | `3.1717263e-05` | `0.0059945627` | **`True`** |
| `H3` | `prose_bpb` | `b32_k1: mamba_diag_pscan - gdn_swa_3to1` | `0.118331879` | `0.0174322662` | `0.00025596267` | `0.0453053925` | **`True`** |
| `H3` | `prose_bpb` | `b1_k32: tmt0_pscan - gdn_gated` | `0.252887114` | `0.0167055073` | `1.32019665e-06` | `0.000269320116` | **`True`** |
| `H3` | `prose_bpb` | `b1_k32: tmt0_pscan - gdn_swa_3to1` | `0.269626446` | `0.0182077342` | `1.53376624e-06` | `0.00030982078` | **`True`** |
| `H1` | `python_bpb` | `gdn_gated: K32 - K1` | `-0.188237417` | `0.0197796608` | `2.96277506e-05` | `0.00562927261` | **`True`** |
| `H2` | `python_bpb` | `gdn_gated - tmt0_pscan: K32 - K1` | `-0.165959176` | `0.0159934161` | `1.67571655e-05` | `0.00326561378` | **`True`** |
| `H3` | `python_bpb` | `b1_k32: tmt0_pscan - gdn_swa_3to1` | `0.145346791` | `0.0195098207` | `0.000143227421` | `0.026210618` | **`True`** |
| `H2` | `python_zero_bpb` | `gdn_gated - tmt0_pscan: K32 - K1` | `-0.20590704` | `0.0252467676` | `8.05721691e-05` | `0.0149058513` | **`True`** |
| `H1` | `ctx_prose` | `gdn_swa_3to1: K32 - K1` | `0.216606248` | `0.0116879583` | `3.3035598e-07` | `6.83836879e-05` | **`True`** |
| `H3` | `total_to_target` | `b32_k1: tmt0_pscan - gdn_swa_3to1` | `1.56527775e+09` | `213555176` | `0.00015867571` | `0.0285616278` | **`True`** |
| `H3` | `total_to_target` | `b1_k32: tmt0_pscan - gdn_gated` | `2.64052927e+09` | `373739221` | `0.000199694585` | `0.0357453308` | **`True`** |

---

## 2. Scope Disclosures & Remediation Guards (`Post-Audit Remediation Addendum`)

All findings from `R-AUDIT-CODEX-W104` and subsequent re-audits were closed without altering `src/`, `scripts/w104_recompute.py`, `pyproject.toml`, the frozen preregistration, the held-out report, or any evidence artifact:

1. **`M1` — Modeled FLOPs Spread:** `0.265176%` is a modeled-FLOPs spread under `w104_protocol.py` (`2x` uniform backward multiplier; re-pricing AdamW from `15` to `18` scalar ops/param/step yields `0.352732%`, still well within `<= 2.5%`).
2. **`M2` — Joint Regime Attribution:** `H1` and `H2` compare joint `(B=32, K=1)` (`0` intervening optimizer updates across carried-state steps of a slab) vs `(B=1, K=32)` (`31` intervening optimizer updates), so `K`, microbatch `B`, and carried-state staleness co-vary in Wave 104 (mooted for follow-up mechanistic separation in Wave 105).
3. **`m1`–`m3` & `I1`–`I2`:** `check_published()` verifies the frozen prefix + exact `$EV/report.md` (`31,019 B`) + manifest anchor + single pinned `4,852 B` addendum (`SHA-256 f035b747337f6a40c2ba41d664f8466d4af54fbb0ede77b85e3ad18ad239ee37`, closing `N2`); FLOP ledger satisfies `total = dense + non_dense + priming + eval` (`non_dense` already includes `adamw`, verified across all `2,320` entries); dev throughput retry (`1,052.611 s -> 710.322 s` at `10` workers) had identical quality/fingerprints (`90/90` cells); Zero-Overlap masks against training lines only (retaining `68` Python held line occurrences shared with dev); `--mode audit --verify-report true` replays saved phase starts and endpoints across all `80` cells and `6,592` arrays (`0.0` drift).
4. **`N1` — Pre-Import Guard & Source-Only `tmt` Loader (`2a3f38b8`):** `scripts/run_w104_iso_total_flops_hybrid_bptt.py` keeps only `26` stdlib top-level imports, rejects pre-imported `tmt`, enforces clean Git working tree/index + on-disk-to-HEAD identity + `0 B` frozen `src/`/`w104_recompute.py`/`pyproject.toml` diffs (`exit 2` on `assume-unchanged`, `skip-worktree`, `.git/info/exclude`, or missing/edited files) BEFORE importing `tmt`, installs `_VerifiedSourceFinder`/`_VerifiedSourceLoader` compiling strictly from verified source bytes with `__cached__ = None` (zero `.pyc` reads during execution), and validates any `__pycache__` `.pyc` magic/hash-or-size/marshal/`CodeType` equality.

---

## 3. Independent Cross-Family Approval (`APPROVED · 10/10`) & WSL1 Verification

- **Provenance & Evidence (`4/4 SHA256SUMS OK` before & after, manifest `f2312daacba3b1faafe6440f41ea02527dc169660b0fb319699093c6602ed73b`):**
  - `ff1064e8a5b5ac8fc865f5910d489f5d582b50717b28baa0a0e3ddac233f2dce  report.md` (`31,019 B`)
  - `de43821ec99e10ddb21319ecb5408c876a5dbda60fd5567056b477ac983b0f2d  rows.jsonl`
  - `a7297795ac8eabc1e54a0a1698b1bf4a0e1a9e1b25803e8432596b8ee5b30d68  summary.json`
  - `f65c7a33c72e4e17ae7f93d17daba4da620cacad0d01aa7654959e74147d2183  weights.npz`
- **Re-Audit #6 Verification (`R-REAUDIT6-CODEX-W104` at `2a3f38b8`):**
  - **CLI Probes (`14/14` matched):** clean HEAD / legacy report / valid caches (`exit 0`); hidden deletions, syntax-invalid source, modified timestamp / unchecked-hash / checked-hash / trailing-byte `.pyc`, ignored extra source, 1-byte addendum edit, and pre-imported `tmt` (`exit 2`).
  - **Native Audit & Standalone Recompute:** `--mode audit --verify-report true` exited `0` in `75.139 s` (`80` cells, `6,592` arrays, bit-exact context gains, `0.0` discrepancies); `python -I -S -B scripts/w104_recompute.py` exited `0` in `0.748 s` (`217` Holm tests, `43` rejections, `max_discrepancy = 0.0`).
  - **WSL1 Linux CPU Pytest (`/root/tmt-venv-cpu/bin/python`, `0755` `TMPDIR`, `nice -n 10`):** Focused Wave 104 tests **`205 passed, 0 deselected`** under `umask 0077` (`225.63 s`) and `umask 0022` (`177.59 s`); full CPU suite **`4,964 passed, 1 skipped [WSL1 renameat2(RENAME_NOREPLACE)], 0 failed, 0 deselected in 1,173.57 s`**.
