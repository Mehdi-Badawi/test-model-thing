> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w46-d41-i48-d52-soft-e2e-stabilized-nolex` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `df79120c04e7804b36723717587c819f4d5a7ba4` *(Note 1 & parity-test remediation over report `1129e32cef34822ea29912ef389b254753b54b42` and freeze `e340d5a82e5e3917d8a686bfb51c99a98c4f0c9e`, based on `origin/mehdi/research-showcase` @ `431ee975883915220a5d00706916644236229444`; `6` Wave 46 files added, `0`-byte diff on Showcase; `0`-byte freeze diff across all 4 prereg/code/script files; lines `1..181` SHA-256 `6735f797d1d22f1a89774227d1b0f9f4573bc225ea0fcda6f95ce5ff6897ea83` preserved byte-for-byte; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 1 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W46-D41-I48-D52-SOFT-E2E-NOLEX`, `mcp:launch:5cd2886ee754841adb2aec8c5b3a87d02632eee70d2039e89ec1c27418754c4e`, `claudeAgent/claude-sonnet-5-5`, **`1980 passed in 769.25s (0:12:49)`** natively on Linux VPS CPU, plus `132 passed` under BOTH `umask 0077` `23.97s` & `umask 0022` `28.12s` VPS and `132 passed` under both umasks on Host R WSL1)

# PR Title: `D#41 × I#48 × D#52`: Label-Free Stabilized Hadamard Soft-KV End-to-End Under Unified `A–P` Alphabet (`68.44%`, `768 B`, `p_holm = 0.00454`, `n = 10`)

## Summary & Held-Out Results (`(9661001, 9661012, 9661023, 9661034, 9661045, 9661056, 9661067, 9661078, 9661089, 9661100)`, `n = 10`, `df = 9`, `1,334.58 s` / `22.24 min`)
Wave 46 (`feat/w46-d41-i48-d52-soft-e2e-stabilized-nolex`) removes Wave 44/45's letter-class shortcut (`A–D` vs `E–P`) by sampling all `16` keys uniformly from the unified `A–P` alphabet (`P(target) = 0.25` per letter) and scales the cohort to `n = 10` (`60` held-out cells, `1,280` queries per lag across `10` seeds, `2,560` pooled overwrite queries, `2`-doc held-out prose `w28` `1,062 B` + `w39` `2,301 B` = **`3,363` scored transitions** after `1` overlap exclusion, training-only smoothed byte unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**; `78` pre-freeze untrained controls max `34.38% < 45%`; `1.9646%` backbone spread, `0.3293%` total spread):
1. **Barrier Break With Zero Auxiliary Supervision (`gdn_soft_kv_e2e_ortho_bal` vs `gdn_salience_kv_e2e`):** Stabilized label-free differentiable soft-KV (bundled Hadamard orthogonal anchors + learnable `log_temperature` scalar `+1` param + gate offset `-1.2`, frozen balance coefficient `0.00`, `768 B` KV carry, **`0` auxiliary address/salience labels**) reaches **`68.44%`** beyond-window recall vs **`24.71%`** discrete hard E2E (**`+43.72 pp`**, `raw p = 7.5704366e-05`, **`p_holm = 0.004542262`**), **`68.98%`** Latest-of-4 (`+43.79 pp`, `p_holm = 0.004551213`), **`11.37%`** Stale-4 (`-12.27 pp`, **`p_holm = 0.000825627`**), **`81.29%`** Latest-of-2 (`+30.00 pp`, `p_holm = 0.001739284`), and **`3.501817 BPB`** (`+1.347712` vs unigram, `+0.582448` vs bigram) — clearing all joint-pass criteria.
2. **Comparison vs Soft Baseline & Global Attention:** `gdn_soft_kv_e2e_ortho_bal` vs `gdn_soft_kv_e2e` (`56.88%` beyond-window, `p_holm = 0.2060219` vs hard E2E) was `+11.56 pp` (two-sided `raw p = 0.340`, `p_holm = 1`, statistically non-significant), with descriptive sample variance ratio `0.5595` (SD `20.51 pp`, range `23.44%–91.15%`, vs baseline SD `27.42 pp`, range `23.70%–88.54%`; nominal `F(9,9)` `p ≈ 0.400`, caveat: paired samples). Against `26.8x`-larger `tmt0_global_attn` (`20,580 B` KV), `gdn_soft_kv_e2e_ortho_bal` (`768 B`) achieved `-17.27 pp` lower Stale-4 (`p_holm = 0.002490839`) and **`-0.132412 BPB`** better held-out prose (**`p_holm = 4.8749922e-06`**).

### Held-Out Recall, Overwrite Selectivity & 2-Doc Prose Table (`n = 10`, `df = 9`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond (`SD`) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `26.09%` | `24.77%` | `26.33%` | `24.77%` | `25.29%` (`1.26`) | `24.84%` | `26.37%` | `50.16%` | `3.430968` (`+1.418561`) | `0 / 384 B` | No |
| `tmt0_global_attn` | `2,545 / 15,186` | `57.97%` | `54.22%` | `53.05%` | `52.73%` | `53.33%` (`24.12`) | `47.23%` | `28.63%` | `59.49%` | `3.634229` (`+1.215300`) | `20,580 / 288 B` | No |
| `gdn_salience_kv_e2e` | `2,594 / 15,235` | `23.98%` | `25.16%` | `24.45%` | `24.53%` | `24.71%` (`2.88`) | `25.20%` | `23.63%` | `51.29%` | `3.535213` (`+1.314316`) | `888 / 240 B` | No |
| `gdn_soft_kv_e2e` | `2,594 / 15,235` | `61.72%` | `57.34%` | `58.98%` | `54.30%` | `56.88%` (`27.42`) | `57.42%` | `14.80%` | `71.80%` | `3.506151` (`+1.343378`) | `768 / 240 B` | No |
| `gdn_soft_kv_e2e_ortho_bal` | `2,595 / 15,236` | `77.27%` | `71.64%` | `68.91%` | `64.77%` | **`68.44%`** (`20.51`) | **`68.98%`** | **`11.37%`** | **`81.29%`** | **`3.501817`** (`+1.347712`) | **`768 / 240 B`** | **Yes** |
| `gdn_salience_kv_sup_inplace` | `2,594 / 15,235` | `99.38%` | `97.97%` | `97.03%` | `93.12%` | `96.04%` (`2.15`) | `97.27%` | `0.78%` | `98.12%` | `3.562991` (`+1.286538`) | `888 / 240 B` | **Yes** |

### Key Registered Paired Holm Contrasts (`m = 72` Recall, `m = 9` Prose, `n = 10`, `df = 9`)
- `gdn_soft_kv_e2e_ortho_bal - gdn_salience_kv_e2e`: Beyond **`+43.72 pp`** (`p_holm = 0.004542262`), Latest-4 **`+43.79 pp`** (`p_holm = 0.004551213`), Stale-4 **`-12.27 pp`** (`p_holm = 0.000825627`), Latest-2 **`+30.00 pp`** (`p_holm = 0.001739284`), `@16/+53.28` (`0.002558886`), `@48/+46.48` (`0.00507555`), `@80/+44.45` (`0.00507555`), `@128/+40.23` (`0.004551213`); Prose `-0.033396 BPB` (`p_holm = 0.23547738`).
- `gdn_soft_kv_e2e_ortho_bal - gdn_soft_kv_e2e`: Beyond `+11.56 pp` (`raw p = 0.340`, `p_holm = 1`), Latest-4 `+11.56 pp` (`1`), Stale-4 `-3.44 pp` (`1`), Latest-2 `+9.49 pp` (`1`), Prose `-0.004334 BPB` (`0.79726609`).
- `gdn_soft_kv_e2e_ortho_bal - tmt0_global_attn`: Beyond `+15.10 pp` (`1`), Stale-4 **`-17.27 pp`** (`p_holm = 0.002490839`), Prose **`-0.132412 BPB`** (`p_holm = 4.8749922e-06`) at `768 B` vs `20,580 B`.
- `gdn_salience_kv_sup_inplace - gdn_soft_kv_e2e_ortho_bal`: Beyond `+27.60 pp` (`p_holm = 0.09397122`), `@128/+28.36` (`p_holm = 0.04731805`), Stale-4 `-10.59 pp` (`p_holm = 0.006973954`), Prose `+0.061174 BPB` (`p_holm = 0.032252263`).

## Cross-Family Audit & Scope Disclosures (`PASS WITH FINDINGS`, `9/10`, `0/0/0/1`)
- Verified `0.0` causality across all 6 arms (init & `σ = 0.5`), default streaming parity `<= 1.19e-06` and `σ = 0.5` parity `<= 7.75e-06` (plus 4-seed `1, 2, 3, 7` relative tolerance checks `<= 1e-5 + 2e-6 * max|logit|` and immutable zero-init carry buffer gradient/state checks), exact byte-for-byte journal rebuild (`6b82f3522bf5dc5a8a26aef1d419794c44b65f62662c6994e0a04bf0b96f2705`), Holm max abs error `1.48e-13`, `132/132` under both `umask 0077` & `0022` VPS, and **`1980 passed in 769.25s (0:12:49)`** on Linux VPS CPU.
- **Note 1 Scope & Delimiter Role Cue Disclosure:** Unified `A–P` eliminates letter-class shortcuts (`P(target) = 0.25`), while target bindings use `:` and decoys use `;` (an input-side role cue received identically by all arms; the label-free arms receive zero auxiliary supervision losses; the matched-delimiter all-colon control is Wave 48).
- **Single Non-Blocking Low Remaining (`VPS-REAUDIT-CLAUDE-W46`):** Note 1 does not explicitly state in prose that the perturbed streaming parity tolerance (`1e-5 + 2e-6 * max|logit|`) is `float32`-only (`float64` not claimed), which appears only in the test comment (`0` impact on code or results).

## Verified LF SHA-256 Manifest (`df79120c04e7804b36723717587c819f4d5a7ba4`)
- **Freeze Commit:** `e340d5a82e5e3917d8a686bfb51c99a98c4f0c9e` (Showcase base `431ee975883915220a5d00706916644236229444`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w46-d41-i48-d52-soft-e2e-nolex`, untracked, verified in report):**
  - `controls.json`: `c15ffba5dc5bac30ed5d229bc840c3bab62d5b99e37e705fb304afe67291a3bb`
  - `dev-1125.json`: `e2ce46df5e722c7b91fc358f3e59540c5bf9296374d456f691deaee077b9abac`
  - `held_out_w46.lock`: `99474b8a0d5c8f5340508ed0178dbce2b39f802de5b11b08a91eb4fcf75d0d5d`
  - `held_out.rows.jsonl`: `4c1726e5411f68c4dcaa9800a57b9b546e016bd54e07f163d5f5962f1e698b7d`
  - `held_out.json`: `6b82f3522bf5dc5a8a26aef1d419794c44b65f62662c6994e0a04bf0b96f2705`
  - `held-run.log`: `64aae1b8c6af1be7b53a140691ba3d7717e770fda509e1537caa46702b0d8770`
  - `audit.log`: `c4ab7e49c41d45cff58465daa5336f4f7726ce747295c1758e062d1907100c66`
  - `parity.json`: `c394ccfc1c84ce000cb05a7fc35569926629169ae5efb51307ff32ad17c858f2`
- **Tracked HEAD Files (`df79120c04e7804b36723717587c819f4d5a7ba4`, LF-normalized SHA-256):**
  - `docs/w46-d41-i48-d52-soft-e2e-nolex-prereg.md`: `05f5a46b85d2a05ea36e0cf3743c00063bc1817b9c971ef5fdeeb31606ed257a`
  - `docs/w46-d41-i48-d52-soft-e2e-nolex.md`: `ed175f3de89232cd9014f099d2d32c8d985e5249a9c09c0a38a536b1833e9068`
  - `scripts/run_w46_soft_e2e_nolex.py`: `065069455c2396c6e62204981283c8fd843aa66643cef26a3c92e6b52fabab5e`
  - `src/tmt/model/w46_soft_e2e_nolex.py`: `be8aa8112d4bb4fd729a77b5190f52ed14c8f5868ff19085b166cb840341ef4d`
  - `src/tmt/runtime/w46_soft_e2e_nolex.py`: `908fae719a9d74931abcf862d3015e730630b0fa02cfb10ccc696fa1f74814e4`
  - `test/runtime/test_w46_soft_e2e_nolex.py`: `74e115b0fa2b1dfb5bfe153e110e1f70215ff875c39659ecf5a828c22a92ef9f`
