> **DRAFT FOR OWNER REVIEW — DO NOT OPEN ON `jrz97619761/test-model-thing` WITHOUT EXPLICIT APPROVAL**
>
> - **Fork Branch:** `Mehdi-Badawi/test-model-thing:feat/w41-d41-i48-swa-vs-alternatives` *(pushed on `origin`)* -> **Target:** `jrz97619761/test-model-thing:experiments`
> - **Commit SHA:** `7b1ddce688a90e808c72ed79fd20868f2141458c` *(remediation Note 1 over `6d2e71d45bd8d0e6d84e98df3dcf717f5ad12be9` and freeze `f0862a97b716f6d06b21cd2b22f75e482aff08de` based on `origin/mehdi/research-showcase` @ `a1f64693db246e938c40bcdb194236f4fc7c889d`; `6` Wave 41 files added, `0` bytes diff on Showcase, prereg & `src/tmt/model/w41_swa_alternatives.py`; report lines `1..86` byte-identical to `6d2e71d4` with SHA-256 `0ba3c0cf61933d5352436d8d05ec2546f2e71f709119480f72d9605a0b5f3ad3`; `0` `.local` emails; `0` tracked `runs/` or `swarm/`)*
> - **Cross-Family Audit Verdict:** **`APPROVED` (`0 Critical / 0 High / 0 Medium / 2 Low`, `9/10`, `0` blockers)** (`VPS-REAUDIT-CLAUDE-W41-D41-I48-WHY-SWA`, `mcp:launch:21f525db852cfc37b825e6d2b2bc24bdda886542236aaf621a518a1fc6c6c6fd`, `claudeAgent/claude-sonnet-5-5`, **`1,521 passed, 0 failed, 0 skipped in 699.70s (0:11:39)`** natively on VPS Linux CPU; all `M1–M2` and `L3–L5` verified closed)

# PR Title: `D#41 × I#48`: Sliding-Window Attention vs Pure Recurrence, Global Attention & Linear Attention (`n = 8`)

## Summary & Held-Out Results (`(6418001..6418078)`, `n = 8`, `df = 7`, `21m 54.32s`, `1,024` Probes/Cell)
Wave 41 (`feat/w41-d41-i48-swa-vs-alternatives`) evaluates six parameter-matched architectures (`1.9261%` backbone parameter spread `2,544–2,593`, `0.3227%` total parameter spread `15,185–15,234`) across four recall lags (`@16`, `@48`, `@80`, `@128`; four-choice chance `25%`) and `539` unseen prose byte transitions, comparing `tmt0_swa` against `pure_tmt0`, `pure_gdn`, `tmt0_global_attn`, `tmt0_swa_salience_kv`, and `tmt0_linear_attn_salience_kv`.

**Honest Outcome Headline:** **Wave 41 does not establish a recall-based reason to choose SWA** (Note 1 supersedes frozen line 3). All `20` registered recall contrasts had `p_holm = 1.00000`, SWA recall stayed at chance (`23.73–26.27%` even at `@16`), and `tmt0_global_attn`'s higher mean recall (`33.50–37.40%`) came from a single seed (`6418001` scoring `128/128` at all four lags; the remaining 7 seeds scored `20–51/128`). Architecturally, SWA cuts peak logical attention state at 256 streamed tokens by **`87.1%`** versus global attention (`2,656 B` vs `20,576 B`).

### Held-Out Results Table (`n = 8`, `df = 7`, `1,024` Four-Choice Probes/Cell, `539` Unseen Prose Bytes)
| Arm | Backbone / Total Params | `@16` | `@48` | `@80` | `@128` | Prose BPB | Peak Attn / Rec Bytes | Stream `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pure_tmt0` | `2,592 / 15,233` | `24.22%` | `23.93%` | `25.10%` | `25.20%` | `7.0313` | `0 / 480 B` | `742.2` |
| `pure_gdn` | `2,548 / 15,189` | `24.71%` | `23.93%` | `24.90%` | `24.22%` | `6.0271` | `0 / 384 B` | `448.2` |
| `tmt0_global_attn` | `2,544 / 15,185` | `34.47%` | `33.50%` | `34.47%` | `37.40%` | `6.5394` | `20,576 / 288 B` | `600.9` |
| `tmt0_swa` | `2,544 / 15,185` | `25.10%` | `25.29%` | `23.73%` | `26.27%` | `6.3930` | `2,656 / 288 B` | `507.0` |
| `tmt0_swa_salience_kv` | `2,593 / 15,234` | `24.32%` | `24.22%` | `26.07%` | `27.73%` | `6.4768` | `4,128 / 288 B` | `414.1` |
| `tmt0_linear_attn_salience_kv` | `2,593 / 15,234` | `27.05%` | `25.88%` | `26.37%` | `27.34%` | `6.4307` | `4,568 / 288 B` | `334.9` |

### Registered Holm Contrasts (`comparator - tmt0_swa`, `n = 8`, `df = 7`)
- **Recall Family (`m = 20` contrasts):** All `20` contrasts across `@16/@48/@80/@128` had `p_holm = 1.00000`.
- **Prose BPB Family (`m = 5` contrasts vs `tmt0_swa` `6.3930`):**
  - `pure_tmt0`: `+0.6383 BPB` (`t(7)=4.7930`, `p_raw=0.00198`, `p_holm=0.00991`)
  - `pure_gdn`: `-0.3659 BPB` (`t(7)=-3.4945`, `p_raw=0.01007`, `p_holm=0.04027`)
  - `tmt0_global_attn`: `+0.1465 BPB` (`t(7)=2.1077`, `p_raw=0.07304`, `p_holm=0.21911`)
  - `tmt0_swa_salience_kv`: `+0.0838 BPB` (`t(7)=0.9450`, `p_raw=0.37613`, `p_holm=0.75227`)
  - `tmt0_linear_attn_salience_kv`: `+0.0377 BPB` (`t(7)=0.2796`, `p_raw=0.78785`, `p_holm=0.78785`)

## Honest Note 1 & Audit Disclosures (`APPROVED 9/10`, `0/0/0/2`)
- **M1 Closure (No Recall Advantage Established):** Note 1 explicitly supersedes frozen line 3: `tmt0_swa` stayed near `25%` chance even within window (`@16 25.10%`), `tmt0_global_attn`'s `33–37%` mean came from seed `6418001` (`128/128` across all four lags; remaining 7 seeds `20–51/128`), and the `87.1%` peak attention-state reduction (`2,656 B` vs `20,576 B`) reflects architecture rather than learned task recall. Non-degenerate recall & sub-bigram prose regimes are investigated in Waves 42–44.
- **M2 Closure (Under-Trained Prose vs Unigram Baseline):** All six arms scored `6.03–7.03 BPB` on the `539`-byte unseen prose corpus, trailing the smoothed byte-unigram baseline (`4.24 BPB`; uniform byte baseline `8.0 BPB`), so prose contrasts reflect optimization dynamics rather than learned language modeling.
- **L3–L5 Closure:** Note 1 documents that the `< 45%` untrained-recall control (`29.69%` max) ran only on dev seed `11` in `dev` mode (not on held-out seeds `6418001..6418078`); `7b1ddce6` added tests covering `_stream`, `verify_freeze`, `summarize`, mocked `run()`, `tokens` validation, portable `_git` lookup, and `publish` `finally` cleanup (`59 passed` WSL1; **`1,521 passed, 0 failed, 0 skipped in 699.70s`** VPS).
- **Two Informational Lows Noted (`VPS-REAUDIT-CLAUDE-W41`):** (1) frozen report line 3 retains legacy phrasing (superseded by Note 1 under the SHA lock on lines `1..86`); (2) one non-`6418001` global-attention cell reached `51/128` (`39.8%`) while aggregating near `~25%`.

## Verified LF SHA-256 Manifest (`7b1ddce688a90e808c72ed79fd20868f2141458c`)
- **Freeze Commit:** `f0862a97b716f6d06b21cd2b22f75e482aff08de` (Showcase base `a1f64693db246e938c40bcdb194236f4fc7c889d`; prior audited commit `6d2e71d45bd8d0e6d84e98df3dcf717f5ad12be9`).
- **Held-Out Artifacts (Host R `/var/tmp/tmt-w41-d41-i48-swa-vs-alternatives/`, untracked):**
  - `held_out.json`: `b78720b3cd62fc7c362b39b59c3839b5748b939c9907baff0020ca978e7305e9`
  - `held_out.rows.jsonl`: `6498ee25f0f86ea67b46074811916ad609e7f6f02b526753c2bcef62a3c55bc6`
  - `held_out_w41.lock`: `3634fb6d4668ddbd495ea11e1ef15c82c98f419516cc3005143e0b7d19d70700`
  - `dev-seed11-1400.json`: `f54275ba39b444f0c0a8f0746e6858612d3e45f124262ccd4bc0708d95a335bc`
- **Tracked HEAD Files (`7b1ddce688a90e808c72ed79fd20868f2141458c`, LF-normalized SHA-256):**
  - `docs/w41-d41-i48-swa-vs-alternatives-prereg.md`: `07f79d775cffbfc09ed2f85e26dbde326e81cd3b1f21db6c3bf00e26ce052539`
  - `docs/w41-d41-i48-swa-vs-alternatives.md`: `fd0256bb9d9ad1746f3ecacb489617914ce1630a6e731d726ec1486643a253e9` *(lines `1..86` SHA-256 `0ba3c0cf61933d5352436d8d05ec2546f2e71f709119480f72d9605a0b5f3ad3`)*
  - `scripts/run_w41_swa_alternatives.py`: `23a7c55d0d01591423974716ef0a2994b22781988c54d5eb3281a0dae1d80145`
  - `src/tmt/model/w41_swa_alternatives.py`: `5018f79f18e28fea6634146a01c5616722e16701d7a002105ea87a3127223c98`
  - `src/tmt/runtime/w41_swa_alternatives.py`: `e84015b3376e91c049524d6c0062e2dfff8e685f0b5ba0c1b08379a315275b83`
  - `test/runtime/test_w41_swa_alternatives.py`: `6d1df3053bd0ce09074d2ccddb94fba60364947b2e43cb293e5e1ffa2396c293`
