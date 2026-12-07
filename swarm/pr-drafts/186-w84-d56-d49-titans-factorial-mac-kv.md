> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:fix/w84-remediate-8d8e9091` *(local on VPS pending external push/sync)* -> **Target:** `jrz97619761/test-model-thing:dev`
> - **Commit Lineage (VPS branch / commits):**
>   - Certified Base: `e58ef9e9729b2bb5854ba57b4555a02e0a243709` (`0` tracked seed collisions on dev `8905001,8905012,8905023` & held-out `10026001..10026078`)
>   - 5-File Freeze: `49c8a1d0e18f9d0dff49a148374ec72f3486477c` (`0 B` frozen-file diff through `8d8e9091`)
>   - Published Report Commit: `8d8e90919e52f0599a6ec1943b4f3c4255142574` (`--mode audit` `exit 0`, `max_error = 7.494005416219807e-16`, `40` cells, `45` controls)
>   - Remediation HEAD (`4` files `+117/-11`, `0` model training/forward/eval/stats math changes): `5f8998b586a444455b57198cdf680facea1a433e` *(strict freeze guard preserved: `--mode audit` intentionally exits `2` `frozen file drift` on `5f8998b`, while strict audit exits `0` on `8d8e9091` and `render_report()` on unchanged `/var/tmp` evidence reproduces committed report byte-for-byte; `0` `.local` emails, `0` co-author trailers, BOM-free LF)*
> - **Experiment & Audit Chain:**
>   - Experiment (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`): `[VPS-W84-CLAUDE-D56-D49-TITANS-FACTORIAL-MAC-KV: Wave 84 D#56 x D#49 Full 2x2 {NLMS, Clipped} x {Std, Marker} Write-Gate/Update-Rule Interaction & Key-Addressed mac_kv_cms_ffn_no_gdn Closing W82 m1-m3 (n=8, 10026001..10026078)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:22291a90-f34b-4e51-bfb6-e5e9673a3761)`
>   - Initial Cross-Family Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`): `[VPS-AUDIT-CODEX-W84: Independent Cross-Family Code, Method, Statistical, MACs & Full Pytest Audit of Wave 84 D#56 x D#49 Titans Factorial & Key-Addressed MAC-KV (8d8e9091, freeze 49c8a1d0, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:cc7a8b99-8711-4371-b41a-8fae8a2f4af8)` — **`PASS WITH FINDINGS` (`8.7/10`, `0 Blocker / 1 Major / 2 Minor / 2 Info`, `4,844 passed in 1,112.70 s`)**
>   - Surgical Remediation (`claudeAgent/claude-sonnet-5-5`, `effort: medium`, `full-access`): `[VPS-REMEDIATE-CLAUDE-W84: Surgical Remediation of VPS-AUDIT-CODEX-W84 M1, m1, m2 & I1 on Wave 84 (fix/w84-remediate-8d8e9091, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:9917bb0a-d86b-4bcd-9f05-bbaf0c9b28df)` — **`4,851 passed, 0 failed, 0 skipped` (`1,103 s`)**
>   - Cross-Family Re-Audit (`codex/gpt-6.2-sol`, `reasoningEffort: medium`, `serviceTier: default`, `full-access`, completed `2026-12-07T03:55:02Z`): `[VPS-REAUDIT-CODEX-W84: Independent Cross-Family Re-Audit of Wave 84 Remediation (fix/w84-remediate-8d8e9091 @ 5f8998b, Linux CPU)](t3-thread://v2/f0a6662e-c1c4-40e0-a011-9cfe95483785/mcp:3da45cb4-fa04-43aa-aa2a-7844f5bc9fa1)` — **`PASS WITH FINDINGS` (`9/10`, `0 Blocker / 0 Major / 1 Minor / 0 Info`, `4,851 passed in 19:04`, PR Draft `#186` UNBLOCKED)**

# PR Title: `D#56 × D#49`: Full 2×2 `{NLMS, Clipped} × {Std, Marker}` Titans Factorial & Key-Addressed `mac_kv_cms_ffn_no_gdn` (`n = 8`)

## 1. Summary & Held-Out Results (`10026001..10026078`, `n = 8`, `df = 7`, `759.6 s <= 2,400 s`)

Wave 84 completes the 2×2 Titans MAG factorial `{NLMS, Clipped} × {Standard Write, Marker Write}` (restoring the fourth cell `mag_clipped_std_write` absent in Wave 82) alongside a strictly key-addressed CMS-FFN MAC arm without GDN (`mac_kv_cms_ffn_no_gdn`, where `W1` is a fixed outer-trained address map over `SiLU(W1 · k)` and `W2` updates online without GDN recurrence) over 8 paired seeds (`10026001..10026078`, `175` updates/cell, `3,383` scored prose bytes, `759.6 s` held-out sweep after `306.3 s` dev calibration).

| Arm | Stored / Active Params | State Bytes | BPB | Recall | Memory-Reset Gap (pp) | Fwd MACs/Token | Train MACs/Cell | Eval MACs/Cell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mag_nlms_std_write` | `27,416 / 27,416` | `1,264` | `3.495051` | `99.12%` | `+73.50` | `26,700` | `10,765,440,000` | `541,689,600` |
| `mag_nlms_marker_write` | `27,416 / 27,416` | `1,264` | `3.463733` | `99.35%` | `+74.51` | `26,700` | `10,765,440,000` | `541,689,600` |
| `mag_clipped_std_write` | `27,416 / 27,416` | `1,264` | `3.493513` | `99.32%` | `+75.36` | `26,756` | `10,788,019,200` | `542,825,728` |
| `mag_clipped_marker_write` | `27,416 / 27,416` | `1,264` | `3.456076` | `99.58%` | `+74.77` | `26,756` | `10,788,019,200` | `542,825,728` |
| `mac_kv_cms_ffn_no_gdn` | `27,396 / 27,396` | `992` | `3.440715` | `99.71%` | `+74.02` | `26,508` | `10,688,025,600` | `558,152,448` |

*MAC convention: counts matrix-vector products, outer products, and explicit squared-norm reductions (`3×` forward for training); evaluation MAC totals are upper-bound full-forward equivalents (`47` recall history tokens evaluate recurrent state only without logits, as clarified in remediation `m2`).*

### Preregistered 17-Test Holm Family (`df = 7`)

| Metric / Endpoint | Contrast | Mean Difference | `t` | Raw `p` | Holm `p` |
|---|---|---:|---:|---:|---:|
| BPB | Update main (`clipped − NLMS`) | `−0.004598` | `−0.655` | `0.533196` | `1` |
| BPB | **Gate main (`marker − std`)** | **`−0.034377`** | **`−4.689`** | **`0.00223618`** | **`0.024598`** |
| BPB | Update × Gate interaction | `−0.006119` | `−0.467` | `0.654428` | `1` |
| BPB | KV vs `mag_nlms_marker_write` | `−0.023019` | `−1.008` | `0.347213` | `1` |
| BPB | KV vs `mag_clipped_marker_write` | `−0.015361` | `−1.005` | `0.348385` | `1` |
| Recall | Update main | `+0.002116` | `+1.255` | `0.249725` | `1` |
| Recall | Gate main | `+0.002441` | `+1.287` | `0.239043` | `1` |
| Recall | Interaction | `+0.000326` | `+0.126` | `0.903065` | `1` |
| Recall | KV vs `mag_nlms_marker_write` | `+0.003581` | `+1.231` | `0.258098` | `1` |
| Recall | KV vs `mag_clipped_marker_write` | `+0.001302` | `+1.000` | `0.350617` | `1` |
| Ablation | NLMS standard memory reset | `+73.50 pp` | `+102.636` | `2.19669e-12` | `3.08593e-11` |
| Ablation | NLMS marker memory reset | `+74.51 pp` | `+81.110` | `1.13981e-11` | `1.36777e-10` |
| Ablation | Clipped standard memory reset | `+75.36 pp` | `+174.571` | `5.34156e-14` | `9.08065e-13` |
| Ablation | Clipped marker memory reset | `+74.77 pp` | `+117.066` | `8.75126e-13` | `1.40020e-11` |
| Ablation | KV memory reset | `+74.02 pp` | `+101.006` | `2.45705e-12` | `3.19417e-11` |
| Ablation | KV CMS-only reset | `+0.00 pp` | `0.000` | `1` | `1` |
| Ablation | KV joint reset | `+74.54 pp` | `+103.603` | `2.05728e-12` | `3.08593e-11` |

1. **Write-Gate Main Effect Confirmed (`-0.034377 BPB`, `Holm p = 0.024598`, unadjusted 95% CI `[−0.051712, −0.017042]`):** Marker-gated memory writing consistently improves language-modeling BPB across both `NLMS` and `Clipped` rules, while update rule (`p_holm = 1`) and interaction (`p_holm = 1`) are null at `n = 8`.
2. **Memory-Dependent `mac_kv_cms_ffn_no_gdn` (`3.440715 BPB`, `99.71%` Recall, `+74.02 pp` Reset Gap):** Clears `>= 40 pp` memory-reset gap and `>= 98%` live recall on `8/8` seeds while `CMS`-only reset shows `0.00 pp` drop and joint reset `+74.54 pp` (`Holm p = 3.08593e-11`). BPB differences vs marker MAG cells remain non-significant (`raw p ≈ 0.35`, `Holm p = 1`); isolating key addressing independently would require a matched MAC comparator. Recall sits near ceiling (`99.12%–99.71%`).

---

## 2. Audit, Remediation & Re-Audit Closure (`0 Blocker / 0 Major`)

- **Initial Codex Audit (`8.7/10`, `B0 / M1 / m2 / I2`):** Verified `0 B` freeze diff (`49c8a1d0 -> 8d8e9091`), `40/40` cells (stdlib replay `max_error = 2.930988785010413e-14`, p-value `5.551115123125783e-16`), `45/45` live controls (`max prefix-logit influence = 0.0`, all `2,880` writes finite with `max_ratio = 1.000000299 <= 1 + 1e-4`), and flagged `M1` (`W82 m1–m3` misidentified in preregistration), `m1` (`update_ratio()` NaN masking), `m2` (full-forward eval MACs disclosure), and `I1` (raw vs Holm wording).
- **Surgical Remediation (`fix/w84-remediate-8d8e9091 @ 5f8998b586a444455b57198cdf680facea1a433e`, `4` files `+117/-11`, `0` math changes):**
  - `M1`: Added `175`-step `cell`-loop LR schedule regression test (`0..174`, constant `0..87`); expanded `stream_ids()` collision guard to `123` streams (dev + held-out + controls, rejected if any low-64-bit collision occurs before calibration/evidence writes); added `"Post-audit remediation"` report addendum separating W82 items from W84's own key-addressed criterion and crediting the W82 NLMS-vs-clipped MAC frontier item as attribution-only.
  - `m1`: Updated `update_ratio()` to propagate `NaN` for non-finite `W2` or ratios (`6` synthetic non-finite tests + finite/NaN probe verified).
  - `m2`: Added full-forward evaluation MACs note and `macs()` docstring without modifying frozen `MAC_NOTE` or published MAC totals.
  - `I1`: Corrected report ablation text to explicitly distinguish raw `p <= 1.13981e-11` vs Holm `p <= 1.36777e-10`.
- **Cross-Family Codex Re-Audit (`9/10`, `B0 / M0 / m1 / I0`, unblocking `#186`):**
  - Confirmed `M1`, `m1`, `m2`, `I1` closed cleanly; `/var/tmp/tmt-w84-titans-factorial-mac-kv` untouched (`0700`/`0600`, `8` SHA-256 unchanged); strict `--mode audit` `exit 2` (`frozen file drift`) on `5f8998b` and `exit 0` (`max_error = 7.494005416219807e-16`, `40` cells, `45` controls) on detached `8d8e9091`; `render_report()` reproduces committed report byte-for-byte; `--out ''` & `--out /tmp` `exit 2`; **`91/91`** W84 tests under `umask 0077` & `0022`; `test_optimizer_traces_once`; **`4,851 passed, 0 failed, 0 skipped` in `19:04`** (`nice -n 15`, 1 thread, isolated PEP 420 startup).
  - **Disclosed Non-Blocking Minor (`m1`):** The `"Post-audit remediation"` addendum in `docs/w84-d56-d49-titans-factorial-mac-kv.md:194` does not explicitly mention that `--mode audit` intentionally exits `2` (`frozen file drift`) on remediation HEAD `5f8998b` while strict freeze audit continues to pass (`exit 0`) on `8d8e9091`.

---

## 3. Verified SHA-256 Manifest (`0` BOM, `0` CRLF)

### Tracked HEAD Files at `5f8998b586a444455b57198cdf680facea1a433e` (`fix/w84-remediate-8d8e9091`)
| Path | Status vs `8d8e9091` | SHA-256 |
|---|---|---|
| `docs/w84-d56-d49-titans-factorial-mac-kv-prereg.md` | Unchanged (`49c8a1d0`) | `c31ff1f820020f0f56314485f08573d830451e6a503f79b86aa3e3775ce26869` |
| `scripts/run_w84_titans_factorial_mac_kv.py` | Unchanged (`49c8a1d0`) | `77e24bbb678bc82ab84dea3c7d798d3f94ce329344bde7fe2b17b952a685b97a` |
| `docs/w84-d56-d49-titans-factorial-mac-kv.md` | Remediated (`5f8998b5`) | `8d17ba2c48e080244e316fa1e891b8b9f3cfaf6bbeaedfe3c85d610cdaed5f44` |
| `src/tmt/model/w84_titans_factorial_mac_kv.py` | Remediated (`5f8998b5`) | `f58ecb3a7b187919f37fef1a58a04b14326d732c0d395158fcbf2219bba19cbb` |
| `src/tmt/runtime/w84_titans_factorial_mac_kv.py` | Remediated (`5f8998b5`) | `cde9b9524d6de98ab1d361ab2a01b280dfb6a2a8e8f23573fdc67cfb9a35631f` |
| `test/runtime/test_w84_titans_factorial_mac_kv.py` | Remediated (`5f8998b5`) | `04bac19bfeb04381ce42b6bc32009a01e71271d309d68bc9dd5fa7e2def194f3` |

### Private `/var/tmp/tmt-w84-titans-factorial-mac-kv` Artifacts (`0700` dir, `0600` files, Unchanged Across Audit & Remediation)
| Path | SHA-256 |
|---|---|
| `calibration.json` | `eb9a1aaa7756dedbfea332b093fa8b5f8ddf97ecc7e855e2dd4a3fac8a6f5c4f` |
| `lock.json` | `46319c9a20ffc5c6694fc42c1b50c93ccc5f1436f67d523a853d1625b15c1dff` |
| `controls.json` | `6a4212b1da5e4193ac1132db2e10b2d30d8e200b09f55743c99d178dbefb3c70` |
| `journal.jsonl` | `f63e2bc76e0d7020441357a6b71d13b6fb02c29595ddd5c398e3644a1af5838e` |
| `payload.json` | `792553a20bcf7c9e7f34c0f2f4316d5a8cf2e88cfb98406a40b8fc1456aa4d42` |
| `dev.log` | `fb316eff12abdedfef816fa8a944b529a2cef35b634c333351091ec8ef69ead0` |
| `dev-aborted.log` | `81f2a07ee0dbcf69d0eac5ef21f4feafbab2701ac0d4ade56a797b861cb23c13` |
| `held.log` | `b6e4fe20bc58cd4eed76e9f68cd02e999c8f520bb8b1665e9ec6b3bc5bcfd62f` |
