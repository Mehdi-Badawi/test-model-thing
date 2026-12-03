> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w45-d41-i48-d52-inplace-overwrite-soft-e2e` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `91313a928b219e40d2377be59309984a4bffec40` *(report commit over freeze `ed56871fc1df5996372cbab9a768dbbc49f03de9`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 45 files added, `0`-byte diff on Showcase; `ed56871f..91313a92` adds ONLY `docs/w45-d41-i48-d52-inplace-overwrite-soft-e2e.md`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 2 Low`, `8.5/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W45-D41-I48-D52-INPLACE-SOFT-E2E`, `mcp:launch:5bed1aaf476b8161e835633d9b4b40fa314ff1dbca3143fb776c67f6fb755a73`, `claudeAgent/claude-sonnet-5-5`, **`1,941 passed, 0 failed, 0 skipped in 741.35s (0:12:21)`** natively on VPS Linux CPU incl. `test_optimizer_traces_once` & `#131` `renameat2`, plus `93/93` under both `umask 0077` & `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: In-Place Key-Matched Overwrite (`28.27% -> 0.15%` Stale) & Label-Free Differentiable Soft-KV End-to-End (`n = 8`)

## Summary & Held-Out Results (`(9551001, 9551012, 9551023, 9551034, 9551045, 9551056, 9551067, 9551078)`, `n = 8`, `df = 7`, `1,291.99 s` / `21.53 min`)
Wave 45 (`feat/w45-d41-i48-d52-inplace-overwrite-soft-e2e`) isolates two targeted fixes to Wave 44 (`#144`) across six parameter-matched architectures (`1.9654%` backbone spread `2,544–2,594`, `0.3293%` total spread `15,185–15,235`; `264` untrained checks max `35.16% < 45%`; `2`-doc held-out prose `w28` `1,062 B` + `w39` `2,301 B` = **`3,363` scored bytes** across `11` paragraphs, `1` overlap excluded, training-only smoothed unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**):
1. **Part A — Supervised In-Place Key-Matched Slot Overwrite (`gdn_salience_kv_sup_inplace` vs `gdn_salience_kv_sup_append`):** Stable physical-slot replacement cuts stale overwrite selection from **`28.27%`** (`append`) down to **`0.15%` (`3 / 2,048` probes)** (**`-28.12 pp`, `p_holm = 1.15534e-05`**) while lifting Latest-of-4 from `71.73%` to **`99.22%`** (**`+27.49 pp`, `p_holm = 2.34148e-05`**) and beyond-window recall from `85.48%` to **`99.06%`** (`+13.57 pp`, `p_holm = 0.000239669`). **Directional improvement PASSED decisively; literal zero elimination (`0/2,048`) failed (`3` stale errors remaining).**
2. **Part B — Label-Free Differentiable Soft-KV End-to-End (`gdn_soft_kv_e2e` vs `gdn_salience_kv_e2e`):** Purely end-to-end differentiable soft addressing (`768 B` KV state, **zero auxiliary address/salience labels**) reached **`67.06%`** beyond-window recall vs `27.31%` hard E2E (`+39.75 pp`, `p_holm = 0.0505166`, seed range `28.12%–81.51%`), **`66.75%`** Latest-of-4 (`+39.70 pp`, **`p_holm = 0.0435903`**), **`11.52%`** Stale-4 (`-15.14 pp`, `p_holm = 0.059083` — and **`-20.26 pp` vs `tmt0_global_attn`'s `31.79%`, `p_holm = 0.00179667`**), **`78.61%`** Latest-of-2 (`+28.03 pp`, **`p_holm = 0.0114872`**), and **`3.442128 BPB`** (**`-0.171329 BPB` vs `tmt0_global_attn`'s `3.613458 BPB`, `p_holm = 0.000112775`**; `-0.106966 BPB` vs `gdn_salience_kv_e2e`, `p_holm = 0.00132636`). **Registered beyond-window barrier-break criterion (`p_holm < 0.05`) narrowly missed `α = 0.05` at `p_holm = 0.0505166` due to variance across `n = 8` seeds (`28.12%–81.51%`)**, directly motivating Wave 46's stabilized `n = 10` zero-lexical-shortcut test.

### Held-Out Recall, Overwrite Selectivity & 2-Doc Prose Table (`n = 8`, `df = 7`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `23.83%` | `25.20%` | `27.25%` | `28.42%` | `26.95%` | `25.68%` | `25.49%` | `49.71%` | `3.416577` (`+1.432952`) | `0 / 384 B` | No |
| `tmt0_global_attn` | `2,544 / 15,185` | `66.89%` | `66.50%` | `64.16%` | `65.72%` | `65.46%` | `54.54%` | `31.79%` | `62.01%` | `3.613458` (`+1.236071`) | `20,580 / 288 B` | **Yes** |
| `gdn_salience_kv_e2e` | `2,594 / 15,235` | `26.56%` | `27.15%` | `27.73%` | `27.05%` | `27.31%` | `27.05%` | `26.66%` | `50.59%` | `3.549094` (`+1.300435`) | `888 / 240 B` | No |
| `gdn_soft_kv_e2e` | `2,594 / 15,235` | `65.92%` | `66.99%` | `68.55%` | `65.62%` | `67.06%` | `66.75%` | **`11.52%`** | `78.61%` | **`3.442128`** (`+1.407400`) | **`768 / 240 B`** | **Yes** |
| `gdn_salience_kv_sup_append` | `2,594 / 15,235` | `87.01%` | `86.04%` | `84.77%` | `85.64%` | `85.48%` | `71.73%` | `28.27%` | `71.73%` | `3.528642` (`+1.320887`) | `888 / 240 B` | **Yes** |
| `gdn_salience_kv_sup_inplace` | `2,594 / 15,235` | **`99.71%`** | **`99.51%`** | **`99.32%`** | **`98.34%`** | **`99.06%`** | **`99.22%`** | **`0.15%`** | **`99.51%`** | `3.565819` (`+1.283710`) | `888 / 240 B` | **Yes** |

### Key Registered Paired Holm Contrasts (`m = 72` Recall, `m = 9` Prose, `n = 8`, `df = 7`)
- `gdn_salience_kv_sup_inplace - gdn_salience_kv_sup_append`: Beyond **`+13.57 pp`** (`p_holm = 0.000239669`), Latest-4 **`+27.49 pp`** (`p_holm = 2.34148e-05`), Stale-4 **`-28.12 pp`** (`p_holm = 1.15534e-05`), Latest-2 **`+27.78 pp`** (`p_holm = 2.37245e-05`), `@16/+12.70` (`3.30637e-05`), `@48/+13.48` (`0.0019872`), `@80/+14.55` (`0.000752254`), `@128/+12.70` (`0.000515595`); Prose `+0.037177 BPB` (`p_holm = 0.392712`).
- `gdn_soft_kv_e2e - gdn_salience_kv_e2e`: Beyond `+39.75 pp` (`p_holm = 0.0505166`, *just above 0.05*), `@80` **`+40.82 pp`** (`p_holm = 0.0323173`), Latest-4 **`+39.70 pp`** (`p_holm = 0.0435903`), Latest-2 **`+28.03 pp`** (`p_holm = 0.0114872`), Stale-4 `-15.14 pp` (`p_holm = 0.059083`), Prose **`-0.106966 BPB`** (`p_holm = 0.00132636`).
- `gdn_soft_kv_e2e - tmt0_global_attn`: Beyond `+1.60 pp` (`p_holm = 1`), Stale-4 **`-20.26 pp`** (`p_holm = 0.00179667`), Prose **`-0.171329 BPB`** (`p_holm = 0.000112775`) at `768 B` vs `20,580 B`.
- `gdn_salience_kv_sup_inplace - tmt0_global_attn`: Latest-4 **`+44.68 pp`** (`p_holm = 0.00410816`), Stale-4 **`-31.64 pp`** (`p_holm = 5.45868e-07`), Latest-2 **`+37.50 pp`** (`p_holm = 0.000187776`).

## Cross-Family Audit & Disclosures (`PASS WITH FINDINGS`, `8.5/10`, `0/0/0/2`)
- Verified `0.0` future-token causality across all 6 arms (default init & `σ = 0.5`), default streaming parity `<= 2.21e-6`, matched in-place cosine (`> 0.80`), zero auxiliary labels on `gdn_soft_kv_e2e` & `gdn_salience_kv_e2e`, exact Holm recalculation (`max abs diff 5.27e-14`), exact `4.849528671` / `4.084264981` baselines over `3,363 B`, distinct `A–D` vs `E–P` key-class caveat honestly disclosed in report, `93/93` under `umask 0077` & `0022`, and **`1,941 passed, 0 failed, 0 skipped in 741.35s`** VPS CPU (`#131` & `test_optimizer_traces_once`).
- **Two Non-Blocking Lows Noted (`VPS-AUDIT-CLAUDE-W45`):**
  1. **L1 (Streaming Unused-Buffer Sensitivity):** `memory` / `states` zero-init carry buffers are unused when initialized to zero (training keeps them identically zero), so artificially perturbing those unused zero buffers breaks streaming parity; runtime path is unaffected.
  2. **L2 (Float32 Parity Tolerance at `σ = 0.5`):** Under random `σ = 0.5` weight perturbation, `tmt0_global_attn` reaches `1.10e-5` max abs logit difference (`cos` / float32 accumulation order vs `1e-5`), while all trained/default paths are `<= 2.21e-6`.

## Verified LF SHA-256 Manifest (`91313a928b219e40d2377be59309984a4bffec40`)
- **Freeze Commit:** `ed56871fc1df5996372cbab9a768dbbc49f03de9` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w45-...`, untracked, verified in report):**
  - `held_out.json`: `dd0b8b75d0881358b63b2bef671222dc99e4c877ce057d90a150ffb23cb98b68`
  - `held_out.rows.jsonl`: `8874f3aa144013c581db85e148824bd5ca7d2814e4885df75374daac15939c10`
  - `held_out_w45.lock`: `279b7c5dc10933fd1b7d4f408a300c215d7601043a6882d00343440bd66ec5d9`
  - `published-summary.json` / `independent-summary.json`: `ed5ab8b6eb82e5aa8e9b7a0c4bb8c6c71ed2c038939351e1d62bf8de98dbe58c`
- **Tracked HEAD Files (`91313a928b219e40d2377be59309984a4bffec40`, LF-normalized SHA-256):**
  - `docs/w45-d41-i48-d52-inplace-overwrite-soft-e2e-prereg.md`: `51b538c98f3b33b7f119ec93c5dadecdcbdbbc66075a0fc8a15cd14956795b6f`
  - `docs/w45-d41-i48-d52-inplace-overwrite-soft-e2e.md`: `4041a49f2e312a28fe29f806f9cbeccbb427fd4aa0577ea881517596cb3f3024`
  - `scripts/run_w45_inplace_soft_e2e.py`: `c4888f6651b7fc47a0d75d20a47954d9e4b2b94c1a2a8100b39026e61a83b6b8`
  - `src/tmt/model/w45_inplace_soft_e2e.py`: `13cc6b324bdf4d901b5400302ebea32551df9d2bbc4a9d832ba3ef249b1436d6`
  - `src/tmt/runtime/w45_inplace_soft_e2e.py`: `5e13cdac1e09a6160d371723bfefd738993a0525e87e8f6275ec2eb568edfb67`
  - `test/runtime/test_w45_inplace_soft_e2e.py`: `a0bcfb8bb60b89b6944c1633b353ee43f3786acb10d931d9fdbc628f5eb1f47a`
