> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w44-d41-i48-d52-overload-selectivity-prose` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `6eeeed58b9da12d8ffe43495469606c87a450c6c` *(report commit over freeze `7dc84fa88b997c05b842e971e2584a0423ffa17e`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 44 files added, `0`-byte diff on Showcase; `7dc84fa8..HEAD` adds ONLY `docs/w44-d41-i48-d52-overload-selectivity-prose.md`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low`, `9.0/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W44-D41-I48-D52-OVERLOAD-SELECTIVITY`, `mcp:launch:8d941e0d1499f7f2add63a7fc189ec93f16f7fe4464b6f6b2ae2f919fb77e62b`, `claudeAgent/claude-sonnet-5-5`, **`1,928 passed, 0 failed, 0 skipped in 640.28s (10:40)`** natively on VPS Linux CPU incl. `test_optimizer_traces_once` & `#131` `renameat2`, plus `80/80` under both `umask 0077` & `umask 0002`)

# PR Title: `D#41 × I#48 × D#52`: Selective Memory Under 8-Slot Overload, Value Distractors, Key Overwrites & 2-Doc Sub-Bigram Prose (`n = 8`)

## Summary & Held-Out Results (`(9443001..9443078)`, `n = 8`, `df = 7`, `22.04 min` / `1,322.29 s`)
Wave 44 (`feat/w44-d41-i48-d52-overload-selectivity-prose`) breaks Wave 42/43's `100%` recall ceiling across six parameter-matched architectures (`1.9654%` backbone parameter spread `2,544–2,594`, `0.3293%` total spread `15,185–15,235`), evaluating selective memory under an `8`-slot KV bank receiving `30` `WXYZ` bytes (`18` key-value bindings across `4` target keys `A–D` + `12` decoy keys `E–P`, plus `12` unbound `WXYZ` noise bytes, with `2` target keys overwritten) alongside a joint **2-document held-out prose corpus** (`w28` `1,062 B` / 3 paragraphs + `w39` `2,301 B` / 8 paragraphs = **`3,363` scored bytes**, smoothed byte-unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**; `264` untrained control checks max `34.38% < 45%`).

- **Supervised vs End-to-End 8-Slot Bank (`+60.84 pp` Beyond-Window Gap at Identical `888 B` KV State):** Adding training-only auxiliary salience and address supervision lifted **`gdn_salience_kv_sup`** to **`85.71%`** beyond-window recall (**`71.53%`** latest-of-4, **`28.47%`** stale-of-4) and **`3.542816 BPB`**, whereas equal-loss **`gdn_salience_kv_e2e`** remained at **`24.87%`** beyond-window / **`25.98%`** latest-of-4 (**`+60.84 pp`, `p_holm = 9.18857e-08`**; latest-of-4 **`+45.56 pp`, `p_holm = 8.49305e-07`**; latest-of-2 **`+21.09 pp`, `p_holm = 0.000533799`**).
- **State Efficiency (`888 B` vs `3,492 B` & `20,580 B`):** `gdn_salience_kv_sup` matched `tmt0_swa_salience_kv_sup` (`85.42%` beyond-window, `+0.29 pp`, `p_holm = 1`) using **`-74.6%`** attention/KV state (**`888 B` vs `3,492 B`**) and beat `tmt0_global_attn` (`68.75%` beyond-window at `20,580 B`, **`-95.7%`** attention/KV state). All six arms beat both smoothed byte-unigram (`4.849529`) and byte-bigram (`4.084265`) prose baselines, and **`gdn_salience_kv_sup` beat `tmt0_swa` by `-0.100560 BPB` (`p_holm = 0.00102898`)**.

### Held-Out Recall, Overwrite Selectivity & 2-Doc Prose Table (`n = 8`, `df = 7`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `24.51%` | `25.68%` | `25.98%` | `25.49%` | `25.72%` | `25.63%` | `24.76%` | `50.39%` | `3.433075` (`+1.416454`) | `0 / 384 B` | No |
| `gdn_salience_kv_e2e` | `2,594 / 15,235` | `25.78%` | `25.10%` | `24.32%` | `25.20%` | `24.87%` | `25.98%` | `25.10%` | `50.44%` | `3.547691` (`+1.301838`) | `888 / 240 B` | No |
| `gdn_salience_kv_sup` | `2,594 / 15,235` | `85.94%` | `85.45%` | `86.72%` | `84.96%` | `85.71%` | `71.53%` | `28.47%` | `71.53%` | `3.542816` (`+1.306712`) | `888 / 240 B` | **Yes** |
| `tmt0_swa` | `2,544 / 15,185` | `60.06%` | `28.22%` | `26.86%` | `23.34%` | `26.14%` | `32.71%` | `26.51%` | `53.61%` | `3.643377` (`+1.206152`) | `2,660 / 288 B` | No |
| `tmt0_swa_salience_kv_sup` | `2,592 / 15,233` | `87.21%` | `84.77%` | `86.52%` | `84.96%` | `85.42%` | `71.73%` | `28.27%` | `71.73%` | `3.620027` (`+1.229502`) | `3,492 / 288 B` | **Yes** |
| `tmt0_global_attn` | `2,544 / 15,185` | `69.04%` | `69.43%` | `69.63%` | `67.19%` | `68.75%` | `55.91%` | `34.18%` | `60.74%` | `3.637927` (`+1.211602`) | `20,580 / 288 B` | **Yes** |

### Key Registered Paired Holm Contrasts (`m = 88` Recall, `m = 11` Prose, `n = 8`, `df = 7`)
- `gdn_salience_kv_sup - gdn_salience_kv_e2e`: Beyond **`+60.84 pp`** (`p_holm = 9.18857e-08`), Latest-4 **`+45.56 pp`** (`p_holm = 8.49305e-07`), Latest-2 **`+21.09 pp`** (`p_holm = 0.000533799`), Stale-4 `+3.37 pp` (`1`), Prose `3.542816` vs `3.547691`.
- `gdn_salience_kv_sup - pure_gdn`: Beyond **`+59.99 pp`** (`p_holm = 9.49239e-08`), Latest-4 **`+45.90 pp`** (`p_holm = 7.44521e-07`), Latest-2 **`+21.14 pp`** (`p_holm = 3.39881e-05`).
- `gdn_salience_kv_sup - tmt0_swa`: Beyond **`+59.57 pp`** (`p_holm = 4.91144e-08`), Latest-4 **`+38.82 pp`** (`p_holm = 0.000127956`), Prose **`-0.100560 BPB`** (`p_holm = 0.00102898`).
- `gdn_salience_kv_sup - tmt0_swa_salience_kv_sup`: Beyond **`+0.29 pp`** (`p_holm = 1`), Latest-4 `-0.20 pp` (`1`), Latest-2 `-0.20 pp` (`1`) at `888 B` vs `3,492 B`.
- `gdn_salience_kv_e2e - tmt0_global_attn`: Beyond `-43.88 pp` (`p_holm = 0.0405383`), Latest-4 `-29.93 pp` (`p_holm = 0.0317785`).
- `pure_gdn - tmt0_swa`: Beyond `-0.42 pp` (`1`), Prose **`-0.210302 BPB`** (`p_holm = 5.28046e-05`).

## Cross-Family Audit & Disclosures (`PASS WITH FINDINGS`, `9.0/10`, `0/0/0/3`)
- Verified `0.0` future-token influence across all 6 arms (even perturbed `σ = 1.0`), streaming logit parity `< 1e-5` (`~1.3–1.6e-6` default init; `8.6e-6` peak under `σ = 0.5`), mutual disjointness across train/dev/held-out prose splits (`w28` `1,062 B` + `w39` `2,301 B` = `3,363 B`), independent smoothed baselines (`4.849528671` unigram / `4.084264981` bigram), equal vs auxiliary supervision disclosure (`_e2e` vs `_sup`), `80/80` tests under `umask 0077` & `0002`, and `1,928 passed, 0 failed, 0 skipped in 640.28s` VPS CPU.
- **Three Non-Blocking Lows Noted (`VPS-AUDIT-CLAUDE-W44`):**
  1. **L1 ("Overload" Framing):** Target keys `A–D` are lexically separable from decoys `E–P`, requiring only `6` distinct key-aware slots (`4` current + `2` stale) against `8` bank slots despite `30` `WXYZ` bytes — i.e., key-class selectivity under a shared value alphabet rather than zero-shortcut slot capacity saturation. *(Resolved in follow-up Wave 46 by drawing all 16 keys from a unified `A–P` alphabet.)*
  2. **L2 (Budget Gate Enforcement):** `budget_pass` is recorded rather than enforced inside `_verify_dev_evidence` (observed estimate `1,275 s` and held-out runtime `1,322.29 s` were both inside `1,200–1,500 s`). *(Enforced in Wave 46.)*
  3. **L3 (Parity Test Coverage):** Unit test checks default-init streaming parity (`~1.3–1.6e-6`); audit independently verified `< 1e-5` (`8.6e-6`) with `σ = 0.5` perturbed weights. *(Added to unit tests in Wave 46.)*

## Verified LF SHA-256 Manifest (`6eeeed58b9da12d8ffe43495469606c87a450c6c`)
- **Freeze Commit:** `7dc84fa88b997c05b842e971e2584a0423ffa17e` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w44-d41-i48-d52-overload-selectivity/`, untracked):**
  - `held_out.json`: `56fb9991cb1d92ae1d94f1025330bff9e5ba088dd94278cf9f44a3bcd05e3002`
  - `held_out.rows.jsonl`: `df48a4313e7395b000b50d503e033c1174cd32ec3c874676dea092d9f3eef4c5`
  - `held_out_w44.lock`: `e7a749a812a361e118ecbbf46a8e1700fcdbaec520fde87a7de51cdd6f5daee9`
  - `rebuilt_summary.json` / `runtime_summary.json`: `8f3fffbd59dacfe364ffbd0cb3a18e810f4a9426d8f96b50c4f01ac8897c681e`
- **Tracked HEAD Files (`6eeeed58b9da12d8ffe43495469606c87a450c6c`, LF-normalized SHA-256):**
  - `docs/w44-d41-i48-d52-overload-selectivity-prose-prereg.md`: `f78534cdfd957230fceb858b8cac3f9d58562bababc012d55251e239cd552be4`
  - `docs/w44-d41-i48-d52-overload-selectivity-prose.md`: `394e1b81492f035442d384654b6188ce3736066421e557c40ecd8214553c0869`
  - `scripts/run_w44_overload_selectivity.py`: `bf94e8c009bbf0b2815d0ed578467ebeae947389133c0e14c44ced1e0d6d3dcc`
  - `src/tmt/model/w44_overload_selectivity.py`: `7e896446a1f95d9402f4e2ac698ffc3aa1896af93cb2406a8582634c1412a51c`
  - `src/tmt/runtime/w44_overload_selectivity.py`: `6b3ddd3442eb13cd2c33f0379e0099a90b35c4fd0c8f7f8c5a0b2df28ef0fd0b`
  - `test/runtime/test_w44_overload_selectivity.py`: `31ac22e57a622e14ef94c8e8ecca2566355ba391d06cf87222f609918c82daa0`
