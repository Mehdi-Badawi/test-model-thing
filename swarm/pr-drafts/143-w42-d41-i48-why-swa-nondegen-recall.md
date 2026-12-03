> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w42-d41-i48-why-swa-nondegen-recall` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `b92d052d9153effc050840fd2f00c77fb62de15c` *(Note 1 remediation over `c55ac21ff303115ed738af6734e53d1378c5bceb` and freeze `441cde48bb3bb0d42dedd7dde4e83da3551fd875` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `6` Wave 42 files added, `0`-byte diff on Showcase, prereg & `src/tmt/model/w42_swa_nondegen.py`; report lines `1..79` byte-identical to `c55ac21f` with LF SHA-256 `332162f9e58aa269333f66b9052bfc71dd07fad3e596def1f9a377f7ada560e3`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 2 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W42-D41-I48-WHY-SWA-NONDEGEN`, `mcp:launch:821e11d1f42629d4b37fd76ab63380632ec2f1df7726289c881f81c53b99aa91`, `claudeAgent/claude-sonnet-5-5`, **`1,517 passed, 0 failed, 0 skipped in 614.90s (0:10:14)`** natively on VPS Linux CPU; `M1–M2` and `L3–L6` verified closed)

# PR Title: `D#41 × I#48 × D#52`: Why Sliding-Window Attention vs `GDN + SalienceKV` in Non-Degenerate Beyond-Window Recall (`n = 8`)

## Summary & Held-Out Results (`(7429001..7429078)`, `n = 8`, `df = 7`, `19m 10.68s` / `1,149.92 s`, `1,024` Probes/Cell)
Wave 42 (`feat/w42-d41-i48-why-swa-nondegen-recall`) establishes a non-degenerate recall regime across six parameter-matched architectures (`1.9654%` backbone parameter spread `2,544–2,594`, `0.3293%` total parameter spread `15,185–15,235`) over four lags (`@16`, `@48`, `@80`, `@128`; `1,024` four-choice probes/cell) and `4,212` scored technical-prose bytes.

- **Local window (`@16`):** Plain SWA (`tmt0_swa`) recovered **`100.00%`** of `1,024` `@16` bindings vs **`28.32%`** for `pure_gdn` (`-71.68 pp`, `p_holm = 1.539e-7`), using **`2,656 B`** of logical attention state at `256` streamed tokens (`-87.1%` vs `tmt0_global_attn`'s `20,576 B`), while falling back to chance (`24.12%–24.80%`) beyond the window (`@48/@80/@128`).
- **Beyond-window recall without SWA (`gdn_salience_kv`):** Replacing one recurrent block with a bounded, training-supervised associative bank raised `gdn_salience_kv` to **`100.00%` at all four lags (`@16/@48/@80/@128`)** (`+75.20 to +75.88 pp` over `tmt0_swa` at `@48/@80/@128`, `p_holm <= 9.969e-9`; `+71.68 to +75.10 pp` over `pure_gdn`, `p_holm <= 1.539e-7`) using **`1,524 B`** of attention/KV state (**`-63.1%`** vs `tmt0_swa_salience_kv`'s `4,128 B` and **`-92.6%`** vs `tmt0_global_attn`'s `20,576 B`).

### Held-Out Results Table (`n = 8`, `df = 7`, `1,024` Probes/Lag, `4,212` Fixed Unseen Prose Bytes)
| Arm | Backbone / Total Params | `@16` | `@48` | `@80` | `@128` | Prose BPB *(see Note 1)* | Peak Attn/KV / Rec B | Stream `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_gdn` | `2,572 / 15,213` | `28.32%` | `25.59%` | `24.90%` | `26.46%` | `8.3237` | `0 / 384 B` | `474.2` |
| `gdn_salience_kv` | `2,594 / 15,235` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `7.4936` | `1,524 / 240 B` | `355.1` |
| `tmt0_swa` | `2,544 / 15,185` | `100.00%` | `24.80%` | `24.71%` | `24.12%` | `7.9648` | `2,656 / 288 B` | `707.8` |
| `tmt0_swa_salience_kv` | `2,592 / 15,233` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `9.2086` | `4,128 / 288 B` | `465.0` |
| `tmt0_global_attn` | `2,544 / 15,185` | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `9.5066` | `20,576 / 288 B` | `751.4` |
| `tmt0_linear_attn_salience_kv` | `2,592 / 15,233` | `99.90%` | `100.00%` | `100.00%` | `100.00%` | `9.0585` | `4,568 / 288 B` | `412.0` |

### Key Registered Recall Holm Contrasts (`m = 32` Recall Family, `n = 8`, `df = 7`)
- `pure_gdn - tmt0_swa`: `@16 -71.68 pp` (`p_holm = 1.539e-7`); `@48 +0.78 pp` (`1.000`), `@80 +0.20 pp` (`1.000`), `@128 +2.34 pp` (`1.000`)
- `gdn_salience_kv - tmt0_swa`: `@16 0.00 pp` (`1.000`), `@48 +75.20 pp` (`p_holm = 9.948e-10`), `@80 +75.29 pp` (`p_holm = 9.969e-9`), `@128 +75.88 pp` (`p_holm = 3.946e-10`)
- `tmt0_swa_salience_kv - tmt0_swa`, `tmt0_global_attn - tmt0_swa`, `tmt0_linear_attn_salience_kv - tmt0_swa` at `@48/@80/@128`: `+75.20 / +75.29 / +75.88 pp` (`p_holm <= 9.969e-9`)
- `gdn_salience_kv - pure_gdn`: `@16 +71.68 pp` (`p_holm = 1.539e-7`), `@48 +74.41 pp` (`p_holm = 5.733e-11`), `@80 +75.10 pp` (`p_holm = 5.974e-9`), `@128 +73.54 pp` (`p_holm = 3.946e-10`)
- `gdn_salience_kv - tmt0_swa_salience_kv`: `0.00 pp` (`p_holm = 1.000`) across all four lags at **`1,524 B` vs `4,128 B` (`-63.1%`)** attention/KV state.

## Honest Note 1 & Audit Disclosures (`APPROVED 9/10`, `0/0/0/2`)
- **M1 Closure (Degenerate Prose Probe Retraction):** Note 1 retracts Wave 42's Holm prose p-values as evidence of language modeling. All six arms scored `7.49–9.51 BPB` (`4/6` above `8.0056 BPB` uniform over 257 symbols; `2.9–4.9` bits worse than `4.61 BPB` add-1 train+dev unigram / `4.54 BPB` add-0.1 unigram / `4.39 BPB` held-out add-1 unigram / `4.32 BPB` held-out oracle) due to `33`-byte training excerpts failing to transfer to `69–970`-byte scored paragraphs. (Sub-bigram joint prose modeling was subsequently resolved in Waves 43–45.)
- **M2 Closure (Recall Ceiling & Equal-Supervision Caveat):** `W/X/Y/Z` appeared only as target values with zero value distractors and zero bank capacity pressure (`4` bindings in `16` slots). Moreover, `pure_gdn` received neither the training-only address labels nor the salience labels given to bank-equipped arms. (Capacity overload and equal-supervision ablations are addressed in Waves 44–45.)
- **L3–L6 Closure:** Note 1 documents off-repo Host R `/var/tmp/tmt-w42*` artifact custody, portable `shutil.which('git')` lookup, comprehensive unit tests (`55 passed` Host R WSL1; **`1,517 passed, 0 failed, 0 skipped in 614.90s`** VPS), pooled WSL1 throughput caveat, and `96 B` prev-embedding / `32`-key cache accounting.
- **Two Informational Lows Noted (`VPS-REAUDIT-CLAUDE-W42`):** (1) frozen lines `3` & `5` keep legacy prose wording (superseded by Note 1 under the lines `1..79` SHA lock); (2) frozen lines `66–79` digest table lists pre-remediation `runtime`/`test` SHAs (superseded by Note 1's remediation digest table).

## Verified LF SHA-256 Manifest (`b92d052d9153effc050840fd2f00c77fb62de15c`)
- **Freeze Commit:** `441cde48bb3bb0d42dedd7dde4e83da3551fd875` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`; prior audited commit `c55ac21ff303115ed738af6734e53d1378c5bceb`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w42-d41-i48-why-swa-nondegen-recall/`, untracked):**
  - `held_out.json`: `c4f167ace373aea6e5a3f2e24e5f4e16e230bd01b3f9eb477a989b921750c04f`
  - `held_out.rows.jsonl`: `e03c865c94e69e20f9b8953d1d5aceee580a1de0be011b8724b31ab4dc456a1e`
  - `held_out_w42.lock`: `6ec2afa811bb1a3b87e98a229af3792e02a1072c5e906347d6060a6d8a52bfb8`
  - `calibration.json`: `10bed556305ffa4a1aeab9722b0fbd6d5b7bba22f48eb92b4bdf238b2221e9d8`
- **Tracked HEAD Files (`b92d052d9153effc050840fd2f00c77fb62de15c`, LF-normalized SHA-256):**
  - `docs/w42-d41-i48-why-swa-nondegen-recall-prereg.md`: `f08b8c4e010c37ce4924628b55a5374c85350443901c759e666504235a68c4da`
  - `docs/w42-d41-i48-why-swa-nondegen-recall.md`: `ed351cc1697f7a4a40ecba3e510ac1583e10fa91bd7ce99d9f1fe6e993538132` *(lines `1..79` SHA-256 `332162f9e58aa269333f66b9052bfc71dd07fad3e596def1f9a377f7ada560e3`)*
  - `scripts/run_w42_swa_nondegen.py`: `b7d31f7440d136dd30103d21c033314b3e7c72d8527d488b0e3d4e69dd45be5d`
  - `src/tmt/model/w42_swa_nondegen.py`: `5d9471f5ceae29e5c0238f50795201ea99e610c33bf63a59a88f50cda7b9a15a`
  - `src/tmt/runtime/w42_swa_nondegen.py`: `8ebadb60f8866d63c30d808f5885d6658e3ba2016e731882e820ba8e655534f3`
  - `test/runtime/test_w42_swa_nondegen.py`: `dd057454b657b4742a93148f3640eed461eb4395d1e2b3655957fdf220a67c31`
