> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `f2a70356007ad21c63f961159ee195128b53c149` *(remediation commit over `105e7e59d5489770d46573a56532733b7e97e0bd`, direct-child freeze `9e3b057effe24b4f18e996a185af32597da04a4b` on `origin/mehdi/research-showcase` @ `a727d0f7bd3fee62075cf13c8da885d647fe8e66`; `6`-file Showcase diff, `4`-file parent diff vs `105e7e59`, `0`-byte freeze diff on prereg/model & untouched `src/tmt/model/i48_benchmark.py`; `0` `.local` emails; `0` `Co-Authored-By` trailers; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CODEX-W55-D41-I48-D52-ZERO-POS-CUE-GROKKING-CURRICULUM`, `mcp:95a3eba4-e458-42a0-bc7b-237f1cf9fc55`, `codex/gpt-6.2-sol medium default`, **`3612 passed in 1015.84s (0:16:55)`** natively on Linux VPS CPU with `0` failures and `0` skips + `360 passed in 38.57s` under `umask 0077` & `360 passed in 38.77s` under `umask 0022`)

# PR Title: `D#41 × I#48 × D#52`: Longer Horizon, Lag Curriculum & Normalized Key-Query Read vs Supervised Reference Under Zero Positional Cues (`48.27%` Combined vs `33.38%` Horizon / `62.75%` Supervised, `n = 8`)

## Summary & Held-Out Results (`(9993001, 9993012, 9993023, 9993034, 9993045, 9993056, 9993067, 9993078)`, `n = 8`, `df = 7`, `2,007.13 s <= 2,400 s`)
Wave 55 (`feat/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum`) tests whether label-free interventions at `1,100` updates (Adam peak `0.0035`, `5%` warmup + cosine decay to `10%`) break the zero-delimiter, zero-positional-cue symmetry barrier on the Wave 53 task (`3,363` scored prose transitions / `11` records / `1` excluded overlapping record; held-out unigram `4.849529 BPB` / bigram `4.084265 BPB`; key-blind readers `25.17%` overall, `27.81%` beyond-window & cutoff-aware, `31.28%` eligible-binding majority; two workers `nice -n 10`):
1. **Honest Negative Result — `Q1` and `Q2` FAIL for All Three Treatments (`0/96` Recall Tests Holm-Significant):** Curriculum raised mean beyond-window recall (`gdn_soft_kv_s16_curriculum` **`45.51%`**, `6/8 <40%`; `gdn_soft_kv_s16_normkey_curriculum` **`48.27%`**, `5/8 <40%`) versus `gdn_soft_kv_s16_horizon` (`33.38%`, `7/8 <40%`) and `pure_gdn` (`25.38%`, `8/8 <40%`), yet NO paired beyond-window contrast in the `96`-test recall family reached Holm significance (`Curriculum - Horizon +12.13 pp`, `raw p = 0.389`, `Holm p = 1`; `Normkey+Curr - Horizon +14.89 pp`, `raw p = 0.372`, `Holm p = 1`; `Normkey+Curr - Pure +22.89 pp`, `raw p = 0.084`, `Holm p = 1`). All three treatment unadjusted 95% prose BPB upper bounds vs `pure_gdn` (`+0.068`, `+0.064`, `+0.066`) failed the `<= +0.05` gate.
2. **Bimodal Seed Behavior Remains Unbroken Across `5–8/8` Collapses:** Individual seeds either remained near `25%` chance or reached `86.7%–100%` (`Horizon` `1/8`, `Curriculum` `2/8`, `Normkey` `1/8`, `Normkey+Curriculum` `2/8` at `100%` + `3` partial `29%–43%`), while dev `normkey` (`79.3%` on `2/3` seeds where write-gate `+0.4` was tuned) did not generalize held out (`34.32%`). `gdn_soft_kv_s16_normkey` alone scored `34.32%` (`+0.94 pp` vs horizon, `Holm p = 1`). *(Per report disclosure, contrasts compare bundled recipes rather than isolated single factors.)*
3. **Supervised In-Place Reference (`62.75%`, `1/8 <40%`):** Scored `62.75%` beyond-window recall (`74.07%` in-window decaying to `52.49%` deep) and `3.631710 BPB` (`0.110–0.125 BPB` worse than treatments, `Holm p = 0.003–0.042`).

### Held-Out Recall, Overwrite Selectivity & Prose Table (`n = 8`, `df = 7`, `3,363` Prose Transitions)
| Arm | Params (Total / BB) | In-Window `<=24` | `25-64` | `65-104` | `105-156` | Beyond-Window | Latest-4 | Stale-4 | Latest-2 | Prose BPB | Seeds `<40%` | Peak Att Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `15,213 / 2,572` | `23.48%` | `24.95%` | `25.03%` | `26.45%` | `25.38%` | `25.12%` | `24.88%` | `49.90%` | **`3.498253`** | `8/8` | `0` |
| `gdn_soft_kv_s16_horizon` | `15,236 / 2,595` | `31.61%` | `33.25%` | `33.83%` | `33.15%` | `33.38%` | `33.01%` | `22.09%` | `55.96%` | `3.507669` | `7/8` | `1,536` |
| `gdn_soft_kv_s16_curriculum` | `15,236 / 2,595` | `44.83%` | `47.00%` | `46.78%` | `42.20%` | `45.51%` | `45.92%` | `18.24%` | `65.58%` | `3.507174` | `6/8` | `1,536` |
| `gdn_soft_kv_s16_normkey` | `15,237 / 2,596` | `33.82%` | `33.91%` | `34.03%` | `35.26%` | `34.32%` | `34.08%` | `21.51%` | `56.98%` | `3.521509` | `7/8` | `1,536` |
| `gdn_soft_kv_s16_normkey_curriculum` | `15,237 / 2,596` | `46.73%` | `48.71%` | `47.83%` | `48.06%` | `48.27%` | `47.80%` | `17.63%` | `66.48%` | `3.506439` | `5/8` | `1,536` |
| `gdn_salience_kv_sup_inplace_s16` | `15,235 / 2,594` | **`74.07%`** | **`70.13%`** | **`63.13%`** | **`52.49%`** | **`62.75%`** | **`67.65%`** | **`11.82%`** | **`78.61%`** | `3.631710` | **`1/8`** | `1,592` |

## Cross-Family Audit & Remediation Closure (`PASS WITH FINDINGS`, `9/10`, `0/0/0/3`)
- **Closed Blockers via `f2a70356` (Zero Held-Out Rerun):** Default `audit_journal(evidence=True)` and `--mode audit` authenticate `held_out.rows.jsonl` and `held_out.json` against the published SHA-256 pins; `_audit_exact_payload()` uses the authenticated return values with zero subsequent disk reads and raises `JournalError` on missing root; the `<= 2,400 s` wall-time cap is enforced before writing the terminal trailer or output (`2400.0` passes, `2400.5` rejects); `L1`/`L3`/`L4` closed (`1 <= used <= capacity`, `0.423466023`, `27.81%` vs `31.28%` majority reader); shared `i48_benchmark.py` untouched.
- **Remaining Non-Blocking Findings (`3` Low, `0` Critical/High/Medium):**
  1. `runtime:1164`: `verify_published` gate checks truthiness (`None`/`0` would also opt out instead of requiring explicit `False`).
  2. `docs:65`: Two interpretation sentences still characterize Normkey `"on its own"` (bundles write gate) and compare Wave 53 (differs in cohort/schedule/budget) after Section `M3` already disclosed bundled recipes.
  3. `docs:75`: Verification text writes `"before anything is rebuilt"` whereas runtime validates manifest/summary before checking pins and launcher reconstruction runs after authentication.
- **Audit Verification:** `VPS-REAUDIT-CODEX-W55` confirmed `f2a70356`, parent `105e7e59`, freeze `9e3b057e`, `0`-byte protected diffs, `6/6` LF digests (`0` CR), and passed `360 passed` (`umask 0077` `38.57s` & `umask 0022` `38.77s`) plus **`3612 passed in 1015.84s (0:16:55)`** natively on VPS CPU (`0` failures, `0` skips).

## Verified LF SHA-256 Manifest (`f2a70356007ad21c63f961159ee195128b53c149`)
- **Freeze Commit:** `9e3b057effe24b4f18e996a185af32597da04a4b` (direct child of Showcase `a727d0f7bd3fee62075cf13c8da885d647fe8e66`).
- **Held-Out Artifacts (Host R untracked in `/var/tmp/tmt-w55-d41-i48-d52-zero-pos-cue-grokking-curriculum`, Holm max abs error `9.07e-14`):**
  - `held_out.rows.jsonl`: `58ca318613a1fc457e87db42e610cea11de6628560dbc630e004a2c41cfda709`
  - `held_out.json`: `bc2e41367248ae72220da4568ea973c8d6701f12575b340b32f6273431df3e1f`
- **Tracked HEAD Files (`f2a70356007ad21c63f961159ee195128b53c149`, LF-normalized SHA-256, `0` CR):**
  - `docs/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum-prereg.md`: `ea0b67eb9a221cdc2e2491584d6f73e7b8c252370bb13c006110297a86fe6c04`
  - `docs/w55-d41-i48-d52-zero-pos-cue-grokking-curriculum.md`: `29966dc1bec0cecb6034436000cca01e5ecb6dfd76e78aa0c84fe4027ac0d3b7`
  - `scripts/run_w55_zero_pos_cue_grokking_curriculum.py`: `8938ff9eb7f0ecffbaeea136d632f7b14db62597cc48265a6159173698e5c017`
  - `src/tmt/model/w55_zero_pos_cue_grokking_curriculum.py`: `56e984d0e3b90e8edb9d04db8d96804f2129a4bdb1339fc54c3b30ae2239a18b`
  - `src/tmt/runtime/w55_zero_pos_cue_grokking_curriculum.py`: `baf64e9d0d96951d3ef5c79707017dd33f46717e5af80f9aaf718e5aba84deea`
  - `test/runtime/test_w55_zero_pos_cue_grokking_curriculum.py`: `5cdafa44f591231f0516ac70f6035ea96d3f0824e71398ad0e96b96493bfe270`
