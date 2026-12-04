> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w48-d41-i48-d52-zero-role-cue-allcolon` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `0740f69695da58677623e56e47ec6d09eb07a5f2` *(freeze `b121a56df17b5b5247da4d3292d82c3ac34bd0c3`, based on `origin/mehdi/research-showcase` @ `5b68ae13602e2ac337f71461ed7f3b8e40486727`; `6` Wave 48 files added, `0`-byte diff on Showcase; freeze..HEAD adds ONLY `docs/w48-d41-i48-d52-zero-role-cue-allcolon.md`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`PASS WITH FINDINGS` (`0 Critical / 0 High / 0 Medium / 3 Low` + `2 Info`, `8.5/10`, `0` blockers)** (`VPS-AUDIT-CLAUDE-W48-D41-I48-D52-ZERO-ROLE-CUE-ALLCOLON`, `mcp:launch:f6c733353e83aec612fe6f6dd1600fb17b097e1aa6f328b7c62c6bea562c72db`, `claudeAgent/claude-sonnet-5-5`, **`2218 passed in 743.78s (0:12:23)`** natively on Linux VPS CPU, plus `142 passed` under BOTH `umask 0077` `21.62s` & `umask 0022` `22.22s` VPS)

# PR Title: `D#41 × I#48 × D#52`: All-Colon Zero-Delimiter-Cue (Fixed Positional Grid) `K:V` Control Fails the 8-Slot Barrier Break (`44.71%` Ortho, `46.12%` Soft, `p_holm = 0.489`, `n = 10`)

## Summary & Held-Out Results (`(9911001, 9911012, 9911023, 9911034, 9911045, 9911056, 9911067, 9911078, 9911089, 9911100)`, `n = 10`, `df = 9`, `550` updates, `1,245.37 s` / `20.76 min`)
Wave 48 (`feat/w48-d41-i48-d52-zero-role-cue-allcolon`) is the matched-delimiter control for Wave 46/47 (`:` vs `;`): all `12` bindings (`8` current + `4` revised) use `K:V` with keys sampled uniformly from `A–H` (`0` `;` delimiter cues, `0` lexical key cues, `12` competing bindings + `12` unbound value bytes competing for **`8` memory slots**, `0` auxiliary labels on label-free arms; `2`-doc held-out prose `w28` `1,062 B` + `w39` `2,301 B` = **`3,363` scored transitions** after `1` overlap exclusion, training-only smoothed unigram **`4.849528671 BPB`**, bigram **`4.084264981 BPB`**; `78` pre-freeze untrained controls max `35.16% < 45%`; `1.9646%` backbone spread, `0.3293%` total spread):
1. **Registered Barrier-Break Criterion FAILS (`Joint Pass = No` on all 6 arms):** Removing the `:` vs `;` delimiter cue collapses `gdn_soft_kv_e2e_ortho` to **`44.71%`** beyond-window recall (vs `25.34%` hard label-free KV: **`+19.38 pp`**, `raw p = 0.00843023015`, **`p_holm = 0.488953349`** n.s., below the `60%` joint-pass threshold). Baseline `gdn_soft_kv_e2e` reaches `46.12%` (`Ortho - Soft = -1.41 pp`, `p_holm = 1`), and even supervised `gdn_salience_kv_sup_inplace` reaches only `44.38%` (`p_holm = 0.0165` vs Hard) under 12-binding vs 8-slot pigeonhole contention (vs `96.04%` in Wave 46 when `;` excluded decoys to `~6` `:` bindings).
2. **Descriptive Variance Reduction Holds:** `gdn_soft_kv_e2e_ortho` cuts beyond-window sample variance (`SD = 18.59 pp`, range `23.96%–78.39%`) vs `gdn_soft_kv_e2e` (`SD = 28.27 pp`, range `24.74%–100.00%`; variance ratio `0.432482`), with both soft arms showing bimodal per-seed outcomes across the 10 held-out seeds.

### Held-Out Recall, Overwrite Selectivity & 2-Doc Prose Table (`n = 10`, `df = 9`, `3,363` Scored Bytes)
| Arm | Params (BB / Total) | `@16` | `@48` | `@80` | `@128` | Beyond (`SD`, Range) | Latest-4 | Stale-4 | Latest-2 | Prose BPB (`+Gain` vs Unigram) | Attn/KV / Rec B | Joint Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `24.69%` | `23.83%` | `23.98%` | `24.45%` | `24.09%` (`1.38`, `21.35–25.26`) | `24.38%` | `24.61%` | `49.49%` | `3.513303` (`+1.336226`) | `0 / 384 B` | No |
| `tmt0_global_attn` | `2,545 / 15,186` | `35.78%` | `34.77%` | `35.31%` | `34.92%` | `35.00%` (`12.71`, `25.00–59.11`) | `31.56%` | `29.80%` | `51.88%` | `3.692430` (`+1.157099`) | `20,580 / 288 B` | No |
| `gdn_salience_kv_e2e` | `2,594 / 15,235` | `25.00%` | `25.16%` | `25.47%` | `25.39%` | `25.34%` (`1.37`, `23.70–27.86`) | `25.62%` | `25.27%` | `50.16%` | `3.610460` (`+1.239068`) | `888 / 240 B` | No |
| `gdn_soft_kv_e2e` | `2,594 / 15,235` | `48.05%` | `46.64%` | `45.47%` | `46.25%` | `46.12%` (`28.27`, `24.74–100.00`) | `46.37%` | `17.38%` | `65.51%` | `3.561274` (`+1.288255`) | `768 / 240 B` | No |
| `gdn_soft_kv_e2e_ortho` | `2,595 / 15,236` | `54.14%` | `48.36%` | `44.61%` | `41.17%` | `44.71%` (`18.59`, `23.96–78.39`) | `46.99%` | `18.98%` | `65.59%` | `3.563287` (`+1.286242`) | `768 / 240 B` | No |
| `gdn_salience_kv_sup_inplace` | `2,594 / 15,235` | `49.84%` | `47.97%` | `44.14%` | `41.02%` | `44.38%` (`9.99`, `27.86–57.55`) | `44.61%` | `24.65%` | `60.27%` | `3.619284` (`+1.230245`) | `888 / 240 B` | No |

### Key Registered Paired Holm Contrasts (`m = 72` Recall, `m = 9` Prose, `n = 10`, `df = 9`)
- `Ortho - Hard`: Beyond `+19.375000 pp` (`[+6.319, +32.431]`, `raw p = 0.00843023015`, `p_holm = 0.488953349`), Latest-4 `+21.367188 pp` (`p_holm = 0.372171877`), Stale-4 `-6.289063 pp` (`p_holm = 0.9927717`), Latest-2 `+15.429688 pp` (`p_holm = 0.215196833`), Prose `-0.047174 BPB` (`p_holm = 0.195297224`).
- `Ortho - Soft`: Beyond `-1.406250 pp` (`[-25.821, +23.009]`, `raw p = 0.899`, `p_holm = 1`), Prose `+0.002013 BPB` (`p_holm = 1`), descriptive beyond-window variance ratio `0.432482`.
- `In-place - Hard`: Beyond **`+19.036458 pp`** (`[+11.709, +26.364]`, `raw p = 0.000235756531`, **`p_holm = 0.0165029572`**), Latest-4 **`+18.984375 pp`** (`p_holm = 0.0183317434`).
- `Ortho - Global`: Prose **`-0.129143 BPB`** (`p_holm = 3.58814914e-05`) at `768 B` vs `20,580 B` KV.

## Cross-Family Audit & Scope Notes (`PASS WITH FINDINGS`, `8.5/10`, `0/0/0/3`)
- Verified all `K:V` bindings carry zero `;` cues, `training_loss` rejects teacher labels on label-free arms, `0.0` future-token causality, `float32` streaming parity across 3 seeds at `σ = 0` & `σ = 0.5`, parameter spreads (`1.9646%` / `0.3293%` incl. `log_temperature`), `0` false Student-t/Holm discrepancies from committed tables, deep-JSON (`500`/`5000`/`7000`), `1e999`, `NaN`, duplicate keys, forged freeze/state-byte rejections, `142/142` under both `umask 0077` (`21.62s`) & `0022` (`22.22s`), and **`2218 passed in 743.78s (0:12:23)`** on Linux VPS CPU.
- **Non-blocking Low/Info audit notes (`0` Critical/High/Medium):** (1) `_validate_row` checks head/embedding constant and `<= 2%` spread rather than exact per-arm counts (`test_w48` verifies exact counts separately); (2) trailer `wall_seconds`/`prose` metadata match payload byte-for-byte rather than recomputed independently (`pinned` via journal SHA in doc); (3) dev seed-11 trained gate at `550` updates was cleared by `tmt0_global_attn` (`61.98%`) while soft/ortho sat at `23.96%`/`23.70%`, yielding bimodal held-out seed curves (`24.74%–100.00%`); (4) Info: `float32`-only parity boundary & VPS absence of Host R's `/var/tmp/tmt-w48-*` logs. *(Directly motivates Wave 50: convergence budget `1,125` updates + 8-vs-16 slots.)*
- **Showcase 55-Topic Audit (`b4f00c42`) Positional Grid Cue Disclosure (`M1`):** While all `12` `K:V` bindings share `:` (`0` `;` delimiter role cues), `episode()` (`src/tmt/runtime/w48_zero_role_cue.py:198`) places the queried value at one of four fixed lag anchors and aligns remaining bindings to `(anchor - 2) % SUPPORT_STRIDE`, enabling a key-blind colon-position predictor to score **`5,856/6,144` (`95.31%`)** beyond-window on synthetic probes (`VPS-AUDIT-CODEX-SHOWCASE-55TOPICS`, directly motivating Wave 53's exchangeable jittered all-colon benchmark).

## Verified LF SHA-256 Manifest (`0740f69695da58677623e56e47ec6d09eb07a5f2`)
- **Freeze Commit:** `b121a56df17b5b5247da4d3292d82c3ac34bd0c3` (Showcase base `5b68ae13602e2ac337f71461ed7f3b8e40486727`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w48-*`, untracked, verified in report):**
  - `controls`: `674f6cb843e2bcf81312d34b2d1f2b33ef2e919ffe25c8f02e2cc2185cb92386`
  - `dev`: `41d43bfc39a001b2ca55591c86e5498c516739e7137ed2889fe7d9aee9d2dce7`
  - `held_out.rows.jsonl`: `6149b4ce93308f86486288b52f17ca9d4d7a4eba81bf4d30a1788e40c6c20498`
  - `held_out.json`: `f39961e39c023d30fa270f5ff09a11b0a509079babc8cf1fd607e8054127c162`
- **Tracked HEAD Files (`0740f69695da58677623e56e47ec6d09eb07a5f2`, LF-normalized SHA-256):**
  - `docs/w48-d41-i48-d52-zero-role-cue-allcolon-prereg.md`: `2a8ab46587acf93a08d9a701e830e13c1f9bb8bccc2cc33c5fa73668ac83cdd2`
  - `docs/w48-d41-i48-d52-zero-role-cue-allcolon.md`: `57c5cb0bc8a4de03a8a1503c36e56c7df41a9da89f98ff484920f4bd0ce2b8d1`
  - `scripts/run_w48_zero_role_cue.py`: `c45dad73f21116477d8707c884beae4ba2d527536211e3d1839cf7a6ba36feb6`
  - `src/tmt/model/w48_zero_role_cue.py`: `e458a62f1970ce5233d838b32548a8a0e76386a9937c89bbbfe23c956c9e11f8`
  - `src/tmt/runtime/w48_zero_role_cue.py`: `0faf63995a31963c962b5d483bd33f2424d3999fee419c428e9299781ef9c71f`
  - `test/runtime/test_w48_zero_role_cue.py`: `520f807b1f12dc6c5aeeae96f925ad9acb1600bd15b82aff36252bf1afb303b2`
